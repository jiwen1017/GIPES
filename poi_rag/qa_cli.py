import json
from pathlib import Path
import sys

from .agent import AgentRunner
from .config import AgentSettings


def add_qa_commands(sub):
    for command in ("ask","chat"):
        parser=sub.add_parser(command,help="Ask one POI question" if command=="ask" else "Interactive POI question CLI")
        if command=="ask":
            parser.add_argument("question")
            parser.add_argument("--trace",type=Path,help="Write a complete trajectory JSON here; default runtime/traces/<unique>.json")
            parser.add_argument("--json",action="store_true",help="Print structured answer, cited sources and trajectory path")
        parser.add_argument("--scope",help="Application-owned scope JSON, or @scope.json")
        parser.add_argument("--lat",type=float,help="Initial search center; later searches may use known place coordinates")
        parser.add_argument("--lon",type=float)
        parser.add_argument("--radius-m",type=float)
        parser.add_argument("--categories",help="Initial categories: cafe,restaurant,outdoor,reading,culture,entertainment,groceries,lodging (coffee also accepted)")
        parser.add_argument("--place-id",action="append",default=[],help="Known merchant ID; repeat for multiple places")
        parser.add_argument("--max-retrievals",type=int,help="Maximum number of tool calls per question")
        parser.add_argument("--quiet",action="store_true",help="Hide intermediate analysis/actions")


def build_scope(args):
    scope={}
    if args.scope:
        scope=json.loads(Path(args.scope[1:]).read_text() if args.scope.startswith("@") else args.scope)
        if not isinstance(scope,dict):
            raise ValueError("scope must be a JSON object")
    return scope


def build_search_context(args):
    context={}
    if args.lat is not None or args.lon is not None:
        if args.lat is None or args.lon is None:
            raise ValueError("--lat and --lon must be supplied together")
        context["center"]={"lat":args.lat,"lon":args.lon}
        context.setdefault("radius_m",3000)
    if args.radius_m is not None:
        if "center" not in context:
            raise ValueError("--radius-m requires --lat and --lon")
        context["radius_m"]=args.radius_m
    if args.categories:
        context["categories"]=[v.strip() for v in args.categories.split(",") if v.strip()]
    if args.place_id:
        context["place_ids"]=list(dict.fromkeys(args.place_id))
    return context


def show_event(kind,data):
    if kind=="model" and data["role"]=="evidence_analysis":
        print("[Analysis] " + data["output"], file=sys.stderr, flush=True)
    elif kind=="action":
        print(f"[Tool {data['call_number']}] {data['tool']} " + json.dumps(data["arguments"], ensure_ascii=False),
              file=sys.stderr, flush=True)
    elif kind=="selection":
        print(f"[Evidence selection] Selected {len(data['keep'])}, added {data['added_sources']}, "
              f"{len(data['active_ids'])} active", file=sys.stderr, flush=True)
    elif kind in ("tool_error","invalid_action","invalid_selection"):
        print(f"[{kind}] {data['error']}",file=sys.stderr,flush=True)


def print_answer(result):
    print(result["answer"])
    if result["sources"]:
        print("\nCited sources")
        for source in result["sources"]:
            label = {"review": "Customer review", "reply": "Owner reply", "metadata": "Place metadata"}[source["source_type"]]
            title=source.get("place_name") or source.get("fields",{}).get("name") or source["place_id"]
            print(f"[{source['evidence_id']}] {title} · {label} · {source['original_evidence_id']}")
    print(f"\nStop reason: {result['stop_reason']} | Tool calls: {result['tool_calls']} | Trace: {result['trace_file']}",
          file=sys.stderr)


def run_qa(args,settings):
    options=AgentSettings()
    if args.max_retrievals is not None:
        options.max_retrievals=args.max_retrievals
        options.__post_init__()
    scope=build_scope(args)
    with AgentRunner(settings,options,scope=scope,search_context=build_search_context(args),on_event=None if args.quiet else show_event) as agent:
        if args.command=="ask":
            result=agent.ask(args.question,trace_path=args.trace)
            if args.json:
                print(json.dumps(result,ensure_ascii=False,indent=2))
            else:
                print_answer(result)
            return
        print("Each question runs its own search. The initial coordinates guide planning, and all "
              "--scope filters apply to retrieval. Enter /exit to quit.", file=sys.stderr)
        while True:
            try:
                question = input("\nYou> ").strip()
            except EOFError:
                break
            if question in ("/exit","/quit"):
                break
            if not question:
                continue
            try:
                print_answer(agent.ask(question))
            except KeyboardInterrupt:
                print("\nQuestion interrupted. The trace was saved.", file=sys.stderr)
            except Exception as exc:
                print(f"Error: {exc}",file=sys.stderr)
