"""Coordinate evidence analysis, retrieval planning, evidence selection, and answer generation."""

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import uuid

from jsonschema import Draft202012Validator

from .config import AgentSettings, Settings, load_environment
from .evidence import EvidenceLedger
from .embedded_prompts import DEFAULT_PROMPTS
from .llm import ChatModel, InputTooLarge
from .tools import PlaceTools, SCHEMAS, VALIDATORS, normalize_arguments

CITATIONS = re.compile(r"\bE\d+\b")


class RepeatedAction(ValueError):
    """An already executed tool request must be revised before execution."""


def citation_ids(text):
    return set(CITATIONS.findall(text))


def tagged(text, tag):
    """Read a single tagged analysis or answer, or accept a plain-text response."""
    matches = re.findall(rf"<{tag}>(.*?)</{tag}>",text,re.S)
    if not matches and f"<{tag}>" not in text and f"</{tag}>" not in text and text.strip():
        return text.strip()
    if len(matches) != 1 or not matches[0].strip():
        raise ValueError(f"Output must contain one nonempty <{tag}>...</{tag}> fragment")
    return matches[0].strip()


def json_object(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    value = json.loads(text,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {x}")))
    if not isinstance(value,dict):
        raise ValueError("Expected one JSON object")
    return value


class AgentRunner:
    def __init__(self, settings=None, agent_settings=None, *, scope=None, search_context=None, tools=None, model=None, on_event=None):
        load_environment()
        self.settings = settings or Settings()
        self.options = agent_settings or AgentSettings()
        self.tools = tools or PlaceTools(self.settings,scope=scope)
        self.search_context = deepcopy(search_context or {})
        if self.search_context:
            # Validate initial search hints without making them permanent filters.
            context_schema={"type":"object","properties":{k:SCHEMAS[1]["parameters"]["properties"][k] for k in ("center","radius_m","categories","place_ids")},
                            "additionalProperties":False,"dependentRequired":{"center":["radius_m"],"radius_m":["center"]}}
            try:
                Draft202012Validator(context_schema).validate(self.search_context)
            except BaseException:
                self.tools.close()
                raise
        try:
            self.model = model or ChatModel(self.options)
        except BaseException:
            self.tools.close()
            raise
        self.on_event = on_event
        self.trace = None
        self.trace_path = None

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def close(self):
        self.model.close()
        self.tools.close()

    def _event(self, kind, **data):
        self.trace["events"].append({"kind":kind,**deepcopy(data)})
        self._save()
        if self.on_event:
            self.on_event(kind,data)

    def _save(self):
        self.trace_path.parent.mkdir(parents=True,exist_ok=True)
        temp = self.trace_path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.trace,ensure_ascii=False,indent=2,allow_nan=False))
        temp.replace(self.trace_path)

    def _generate(self, stage, payload, validator):
        last_error = None
        last_exception = None
        for attempt in range(self.options.json_retries+1):
            request = deepcopy(payload)
            if last_error:
                request["format_feedback"] = "Correct the format, arguments, action, or citations: " + last_error
            reply = self.model.complete(stage, DEFAULT_PROMPTS[stage], request)
            self._event("model",role=stage,input=request,output=reply.text,model=reply.model,usage=reply.usage,
                        elapsed_s=reply.elapsed_s,repair=attempt>0,
                        native_reasoning_chars=reply.native_reasoning_chars,finish_reason=reply.finish_reason,
                        reasoning_format=reply.reasoning_format)
            try:
                return validator(reply.text)
            except (ValueError,TypeError,KeyError) as exc:
                last_exception = exc
                last_error = str(exc)[:500]
        if isinstance(last_exception,RepeatedAction):
            raise last_exception
        raise ValueError(f"{stage} invalid output after bounded repair: {last_error}")

    def _known_places(self, ids):
        found=[]
        for pid in sorted(ids):
            row=self.tools.store.conn.execute("SELECT place_id,name,lat,lon FROM places WHERE place_id=?",(pid,)).fetchone()
            if row:
                item={"place_id":row["place_id"],"name":row["name"]}
                if row["lat"] is not None and row["lon"] is not None:item["location"]={"lat":row["lat"],"lon":row["lon"]}
                found.append(item)
        return found

    @staticmethod
    def _check_citations(text, available):
        unknown=citation_ids(text)-set(available)
        if unknown:
            raise ValueError("Unknown evidence references: "+", ".join(sorted(unknown)))
        return text

    def _action(self, text, known, calls=()):
        action=json_object(text)
        if action=={"action":"answer"}:
            return action
        if set(action)!={"action","tool","arguments"} or action["action"]!="retrieve" or action["tool"] not in VALIDATORS:
            raise ValueError("Use retrieve with one valid tool/arguments, or {\"action\":\"answer\"}")
        args=normalize_arguments(action["tool"], action["arguments"])
        action["arguments"]=args
        errors=list(VALIDATORS[action["tool"]].iter_errors(args))
        if errors:
            raise ValueError(errors[0].message)
        if set(args.get("place_ids",[]))-known:
            raise ValueError("place_ids must come from known_places or previous tool results")
        centers=[c for c in (self.tools.scope.get("center"),self.search_context.get("center"))if c]
        centers.extend(c["center"]for c in self.tools.scope.get("geo_constraints",[]))
        centers.extend(p["location"]for p in self._known_places(known)if"location"in p)
        requested=([args["center"]]if args.get("center")is not None else [])+[c["center"]for c in args.get("geo_constraints",[])]
        for center in requested:
            if not any(all(abs(center[k]-allowed[k])<=1e-7 for k in ("lat","lon"))for allowed in centers):
                raise ValueError("Use an application-provided center or a known place's coordinates; do not invent coordinates")
        signature=json.dumps([action["tool"],args],sort_keys=True,ensure_ascii=False)
        if any(c["signature"]==signature for c in calls):
            raise RepeatedAction(
                "This tool call has already run. Use recent_calls and the missing information to choose "
                "a different query, a different tool, or the answer action."
            )
        return action

    @staticmethod
    def _selection(text, available):
        result=json_object(text)
        validator=Draft202012Validator({"type":"object","required":["keep"],"additionalProperties":False,
                                       "properties":{"keep":{"type":"array","items":{"type":"string"},"uniqueItems":True}}})
        errors=list(validator.iter_errors(result))
        if errors:
            raise ValueError(errors[0].message)
        if set(result["keep"])-set(available):
            raise ValueError("The evidence selector may select only IDs present in new_evidence")
        return result["keep"]

    def ask(self, question, *, trace_path=None):
        if not question.strip():
            raise ValueError("Question cannot be empty")
        model_question = question
        center = self.search_context.get("center")
        if center and not all(str(center[k]) in question for k in ("lat", "lon")):
            model_question += f"\n\nStarting coordinates:\nLongitude: {center['lon']}\nLatitude: {center['lat']}"
        if not self.tools.store.meta("dataset"):
            raise ValueError(f"No imported dataset in {self.settings.db_path}; run ingest first")
        trace_dir=Path(os.environ.get("POI_TRACE_DIR",self.settings.runtime_dir/"traces"))
        self.trace_path=Path(trace_path) if trace_path else trace_dir/(datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:8]+".json")
        if self.trace_path.exists():
            raise FileExistsError(f"Trace already exists: {self.trace_path}")
        self.trace={"question":question,"scope":deepcopy(self.tools.scope),"search_context":deepcopy(self.search_context),"status":"running",
                    "configuration":{"max_retrievals":self.options.max_retrievals,"thinking":self.options.enable_thinking,
                                     "models":{stage: self.options.model_for_stage(stage) for stage in DEFAULT_PROMPTS}},"events":[]}
        ledger=EvidenceLedger()
        history=[]
        calls=[]
        known=set(self.tools.scope.get("allowed_place_ids",[]))|set(self.search_context.get("place_ids",[]))
        latest=""
        stop_reason="planner_answer"
        try:
            while True:
                # Enforce the retrieval budget locally without exposing the limit to the planner.
                if len(calls)>=self.options.max_retrievals:
                    stop_reason="budget_exhausted"
                    break
                recent=history[-self.options.history_turns:] if self.options.history_turns else []
                def analysis_validator(text):
                    if re.search(r"<\s*/?\s*(?:tool_code|tool_call|function_call)\b", text, re.I):
                        raise ValueError("Analyze the evidence without generating a tool call.")
                    if re.search(r"<\s*/?\s*think\s*>", text, re.I):
                        raise ValueError("Put the brief analysis inside <analysis> tags.")
                    return self._check_citations(tagged(text, "analysis"), ledger.active)
                try:
                    analysis_input={"question":model_question,"context":ledger.context(),"history":recent,
                                    "known_places":self._known_places(known)}
                    latest=self._generate("evidence_analysis",analysis_input,analysis_validator)
                    tool_context={"known_places":self._known_places(known),
                                  "recent_calls":[{k:v for k,v in c.items() if k!="signature"} for c in calls[-8:]]}
                    planning_input={"tool_definitions":SCHEMAS,"question":model_question,"history":recent,
                                    "current_thought":latest,"tool_context":tool_context}
                    action=self._generate("retrieval_planning",planning_input,lambda text:self._action(text,known,calls))
                except InputTooLarge:
                    stop_reason="context_budget_exhausted"
                    break
                except RepeatedAction as exc:
                    self._event("repeat_guard",error=str(exc))
                    stop_reason="repeat_guard"
                    break
                except ValueError as exc:
                    self._event("invalid_action",error=str(exc))
                    stop_reason="invalid_action"
                    break
                if action["action"]=="answer":
                    break
                signature=json.dumps([action["tool"],action["arguments"]],sort_keys=True,ensure_ascii=False)
                call={"tool":action["tool"],"arguments":action["arguments"],"signature":signature}
                calls.append(call)
                self._event("action",tool=call["tool"],arguments=call["arguments"],call_number=len(calls))
                try:
                    result=self.tools.call(call["tool"],call["arguments"])
                except Exception as exc:
                    self._event("tool_error",error=str(exc))
                    call["status"]="error"
                    stop_reason="tool_error"
                    break
                new,groups=ledger.register(call["tool"],result)
                known.update(s["place_id"] for s in new.values())
                model_result = ledger.new_evidence()
                self._event("tool_result",tool=call["tool"],result=result,model_result=model_result,
                            source_aliases={s["original_evidence_id"]:a for a,s in new.items()})
                summary = {k: deepcopy(model_result[k]) for k in ("status", "empty_reason", "not_found_or_outside_scope") if k in model_result}
                summary["returned_places"] = len(model_result["places"])
                if "candidate_places" in result.get("retrieval", {}):
                    summary["candidate_places"] = result["retrieval"]["candidate_places"]
                call.update(status="ok",returned_sources=len(new),result_summary=summary)
                try:
                    selection_input={"question":model_question,"history":recent,"current_thought":latest,
                                     "new_evidence":model_result}
                    keep=self._generate("evidence_selection",selection_input,lambda text:self._selection(text,new))
                except InputTooLarge:
                    stop_reason="context_budget_exhausted"
                    break
                except ValueError as exc:
                    self._event("invalid_selection",error=str(exc))
                    stop_reason="invalid_selection"
                    break
                before=set(ledger.active)
                if not ledger.append(keep,groups,self.options.max_context_chars):
                    stop_reason="context_budget_exhausted"
                    break
                call["added_sources"]=len(set(ledger.active)-before)
                self._event("selection",keep=keep,added_sources=call["added_sources"],active_ids=list(ledger.active))
                history.append(latest)
            def answer_validator(text):
                return self._check_citations(tagged(text,"answer"),ledger.active)
            answer_input={"question":model_question,"context":ledger.context(),"latest_thought":latest}
            answer=self._generate("answer_generation",answer_input,answer_validator)
            cited=citation_ids(answer)
            sources=[deepcopy(s) for eid,s in ledger.active.items() if eid in cited]
            output={"answer":answer,"stop_reason":stop_reason,"tool_calls":len(calls),"sources":sources,"trace_file":str(self.trace_path)}
            self.trace.update(status="complete",result=output,context=list(ledger.active.values()),evidence_store=ledger.all_sources)
            self._save()
            return output
        except BaseException as exc:
            self.trace.update(status="interrupted" if isinstance(exc,KeyboardInterrupt) else "error",error=str(exc),
                              context=list(ledger.active.values()),evidence_store=ledger.all_sources)
            self._save()
            raise
