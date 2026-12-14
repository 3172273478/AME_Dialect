"""Read-only host GDB observer for locked MinorCPU target lifecycles."""
import gdb
import json
import os
import time
import hashlib
import shlex
import traceback

from pathlib import Path

request_path = Path(os.environ["AME_PRIMARY_REQUEST"])
out = request_path.parent
request = json.loads(request_path.read_text())
NAME = "gem5::RiscvISAInst::Ztt_" + request["instruction"].replace(".", "_") + "::execute"

def frame():
    f = gdb.newest_frame()
    return (f.name() or "") if f else ""

def context(caller_name):
    f = gdb.newest_frame()
    xc = f.read_var("xc")
    if xc.is_optimized_out or not int(xc):
        raise RuntimeError("xc unavailable")

    caller = f.older()
    if caller is None or caller_name not in (caller.name() or ""):
        raise RuntimeError("Expected lifecycle caller unavailable: " + caller_name)

    c = caller.read_var("context")
    t = c.type.strip_typedefs()

    if c.is_optimized_out or t.code != gdb.TYPE_CODE_STRUCT or t.tag != "gem5::minor::ExecContext":
        raise RuntimeError("Unexpected context type: " + str(t))

    p = c.address
    if p is None or not int(p):
        raise RuntimeError("Context address unavailable")

    base = p.cast(xc.type)

    if int(base) != int(xc):
        raise RuntimeError("Context/xc identity mismatch")

    print("CONTEXT_BOUND", hex(int(p)), flush=True)
    return p

def ident(p):
    inst = p.dereference()

    data = {"address": hex(int(p))}

    for k in (
        "threadId",
        "streamSeqNum",
        "predictionSeqNum",
        "lineSeqNum",
        "fetchSeqNum",
        "execSeqNum"
    ):
        data[k] = int(inst["id"][k])

    ptrs = {}

    def walk(v, depth=0):

        if depth > 12:
            return

        t = v.type.strip_typedefs()

        if t.code == gdb.TYPE_CODE_PTR:

            if (
                "gem5::PCStateBase"
                in str(t.target().strip_typedefs())
                and int(v)
            ):
                ptrs[int(v)] = v

        elif t.code in (
            gdb.TYPE_CODE_STRUCT,
            gdb.TYPE_CODE_UNION
        ):
            for f in t.fields():

                try:

                    if f.is_base_class:
                        walk(v.cast(f.type), depth + 1)

                    elif f.name:
                        walk(v[f.name], depth + 1)

                except Exception:
                    pass

    walk(inst["pc"])

    if len(ptrs) != 1:
        raise RuntimeError(
            "PC pointer unavailable or ambiguous"
        )

    pc = next(iter(ptrs.values())).dereference()

    data["pc"] = int(pc["_pc"])
    data["micro_pc"] = int(pc["_upc"])

    return data

COMMIT = "gem5::minor::Execute::commitInst"
ACCOUNT = "gem5::minor::Execute::doInstCommitAccounting"

KEYS = (
    "address",
    "pc",
    "micro_pc",
    "threadId",
    "streamSeqNum",
    "predictionSeqNum",
    "lineSeqNum",
    "fetchSeqNum",
    "execSeqNum"
)

start = time.monotonic()
exits = []

def log(label, data=None):
    print(
        "%.3fs %s %s" % (
            time.monotonic() - start,
            label,
            "" if data is None else json.dumps(data)
        ),
        flush=True
    )

def save(name, data):
    (out / (name + ".json")).write_text(
        json.dumps(data, indent=2) + "\n"
    )

def step(label, fn):
    log("BEGIN " + label)
    value = fn()
    log("END " + label)
    return value

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)

def breakpoint(name):
    b = gdb.Breakpoint(name, internal=True)
    b.silent = True

    require(
        not b.pending
        and len(b.locations) == 1
        and b.locations[0].address is not None,
        "Breakpoint not unique: " + name
    )

    return b

def unwrap(v):
    while v.type.strip_typedefs().code in (
        gdb.TYPE_CODE_REF,
        gdb.TYPE_CODE_RVALUE_REF
    ):
        v = v.referenced_value()

    return v

def dyn_from_frame():
    inst = unwrap(
        gdb.newest_frame().read_var("inst")
    )

    return ident(inst["data"])

def same_id(a, b):
    return all(a[k] == b[k] for k in KEYS)

# Typed thread binding

def thread_ptr(ctx):
    t = unwrap(ctx.dereference()["thread"])

    if t.type.strip_typedefs().code == gdb.TYPE_CODE_PTR:
        t = t.dereference()

    require(
        t.type.strip_typedefs().tag == "gem5::SimpleThread",
        "Unexpected thread type: " + str(t.type)
    )

    p = t.address

    require(
        p is not None and int(p) != 0,
        "Thread address unavailable"
    )

    return gdb.Value(int(p)).cast(p.type)

# ISA binding without explicit global type lookup

def isa_binding(t):
    p = t.dereference()["isa"]

    require(
        p.type.strip_typedefs().code == gdb.TYPE_CODE_PTR
        and int(p),
        "ISA pointer unavailable"
    )

    dt = step(
        "ISA_DYNAMIC_TYPE",
        lambda: p.dynamic_type
    )

    require(
        dt.strip_typedefs().code == gdb.TYPE_CODE_PTR
        and dt.target().strip_typedefs().tag
        == "gem5::RiscvISA::ISA",
        "Unexpected dynamic ISA type: " + str(dt)
    )

    q = step(
        "ISA_TYPED_CAST",
        lambda: p.cast(dt)
    )

    require(
        int(q) != 0
        and int(q.cast(p.type)) == int(p),
        "ISA pointer roundtrip mismatch"
    )

    return int(p), dt

# Read actual inferior memory

def dump(vec, filename, size):
    v = vec["_M_impl"]

    a = int(v["_M_start"])
    b = int(v["_M_finish"])

    require(
        a > 0 and b - a == size,
        "Unexpected vector size: " + filename
    )

    raw = bytes(
        gdb.selected_inferior().read_memory(a, size)
    )

    require(
        len(raw) == size,
        "Short read: " + filename
    )

    (out / filename).write_bytes(raw)

    return {
        "address": hex(a),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()
    }

# Complete physical snapshots

def snapshot(label, t, isa, target, pid, host_thread):
    require(
        gdb.selected_inferior().pid == pid
        and gdb.selected_thread().global_num == host_thread,
        "Inferior/thread changed"
    )

    log("SNAPSHOT_BEGIN", label)

    obj = t.dereference()

    meta = {
        "frame": frame(),
        "thread": hex(int(t)),
        "pid": pid,
        "host_thread": host_thread,
        "target": target,
        "banks": {}
    }

    for bank, idx, geom in (
        ("matrix", 5, (72, 8, 256)),
        ("integer", 0, (33, 3, 8)),
        ("float", 1, (32, 3, 8))
    ):

        def read_bank():
            rf = obj["regFiles"]["_M_elems"][idx]

            got = tuple(
                int(rf[k])
                for k in (
                    "_size",
                    "_regShift",
                    "_regBytes"
                )
            )

            require(
                got == geom,
                "Geometry mismatch: " + bank + repr(got)
            )

            return dict(dump(rf["data"], label + "-" + bank + ".bin",
                             got[0] << got[1]), geometry=list(got))

        meta["banks"][bank] = step(
            label + "/" + bank,
            read_bank
        )


    def csr():
        p = obj["isa"]

        require(
            int(p) == isa[0],
            "ISA identity changed"
        )

        q = p.cast(isa[1])

        return dump(
            q.dereference()["miscRegFile"],
            label + "-csr-raw.bin",
            1600
        )

    meta["banks"]["csr-raw"] = step(
        label + "/csr-raw",
        csr
    )

    save(label, meta)

    log("SNAPSHOT_COMPLETE", label)

def finish_value():
    class ReturnProbe(gdb.FinishBreakpoint):
        def stop(self):
            self.hit = True
            try:
                self.captured = self.return_value
            except Exception as error:
                print("CAPTURE_ERROR", repr(error), flush=True)
            return True

        def out_of_scope(self):
            self.escaped = True

    bp = ReturnProbe(gdb.newest_frame(), internal=True)
    bp.hit = False
    bp.escaped = False
    bp.captured = None

    gdb.execute("continue")

    print("RETURN_BOUNDARY", bp.hit, bp.escaped, frame(), flush=True)
    require(bp.hit and not bp.escaped, "Return boundary not reached")

    value = bp.captured
    if value is not None:
        try:
            value = unwrap(value)
            value.fetch_lazy()
            if value.is_optimized_out or getattr(value, "is_unavailable", False):
                value = None
            else:
                print("TYPED_RETURN_TYPE", str(value.type), flush=True)
                print("TYPED_RETURN_VALUE", str(value), flush=True)
        except Exception as error:
            print("TYPED_RETURN_ERROR", repr(error), flush=True)
            value = None

    if value is None:
        print("TYPED_RETURN_NONE", flush=True)

    return value


def fault_return(value):
    require(value is not None, "Typed Fault unavailable")
    kind = str(value.type.strip_typedefs())
    require("shared_ptr" in kind, "Unexpected Fault return type")
    pointer = value["_M_ptr"]
    require(pointer.type.strip_typedefs().code == gdb.TYPE_CODE_PTR,
            "Unexpected Fault pointer")
    return {"fault_pointer": int(pointer), "type": kind}


def result_record(status, **details):
    artifacts = {}
    for file in sorted(out.iterdir()):
        if (file.suffix in (".json", ".bin")
                and file.name not in ("request.json", "result.json", "gdb.artifacts.json")
                and file.is_file()):
            artifacts[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    save("result", {"status": status, "exit_codes": exits,
                    "artifacts": artifacts, **details})


def configure():
    for command in (
        "set pagination off",
        "set confirm off",
        "set may-call-functions off",
        "set disable-randomization off",
        "set breakpoint pending off",
        "set print elements 16",
    ):
        gdb.execute(command)
    gdb.events.exited.connect(
        lambda event: exits.append(getattr(event, "exit_code", None)))


def run_inferior():
    # GDB's run command replaces the argument list when given arguments.
    # Reuse the exact argv recorded by the caller, including the --cmd value.
    arguments = shlex.join(request["inferior_args"])
    destination = shlex.quote(str(out / "inferior.log"))
    gdb.execute("run " + arguments + " > " + destination + " 2>&1")


def register_main():
    bp = breakpoint(NAME)
    run_inferior()
    while True:
        require(gdb.selected_inferior().pid and NAME in frame(),
                "Target execution not reached")
        ctx = context(COMMIT)
        target = ident(ctx.dereference()["inst"]["data"])
        word = int(gdb.newest_frame().read_var("this")
                   .dereference()["machInst"]["instBits"])
        if target["pc"] == request["pc"]:
            require(word == request["word"] and target["micro_pc"] == 0,
                    "Target encoding or micro-PC differs")
            break
        gdb.execute("continue")
    target["word"] = hex(word)
    save("target", target)
    pid = gdb.selected_inferior().pid
    host_thread = gdb.selected_thread().global_num
    thread = thread_ptr(ctx)
    isa = isa_binding(thread)
    bp.enabled = False

    def snap(label):
        snapshot(label, thread, isa, target, pid, host_thread)

    # commitInst returns completion, not the committed out-parameter.
    caller = gdb.newest_frame().older()
    committed_ref = unwrap(caller.read_var("committed"))
    require(committed_ref.type.strip_typedefs().code == gdb.TYPE_CODE_BOOL
            and committed_ref.address is not None,
            "Commit out-parameter unavailable")
    committed_ptr = committed_ref.address

    snap("before")
    fault = finish_value()
    require(COMMIT in frame(), "Execute return frame differs")
    current = ident(ctx.dereference()["inst"]["data"])
    require(same_id(current, target), "Execute return identity differs")
    save("after-return-id", current)
    snap("after-return")
    returned = fault_return(fault)
    save("execute-return", returned)

    completed = finish_value()
    require("gem5::minor::Execute::commit" in frame() and COMMIT not in frame(),
            "Commit return frame differs")
    snap("after-commitInst")
    require(completed is not None, "Typed commit return unavailable")
    require(completed.type.strip_typedefs().code == gdb.TYPE_CODE_BOOL,
            "Unexpected commit return type")
    commit = {"completed": bool(int(completed)),
              "committed": bool(int(committed_ptr.dereference()))}
    save("commit-return", commit)

    normal = not returned["fault_pointer"] and all(commit.values())
    if normal:
        account = breakpoint(ACCOUNT)
        gdb.execute("continue")
        require(ACCOUNT in frame(), "Commit accounting not reached")
        current = dyn_from_frame()
        require(same_id(current, target), "Commit accounting identity differs")
        save("accounting-id", current)
        snap("commit-accounting-entry")
        account.enabled = False
    # A fault or incomplete commit is observed data, not an observer exception.
    # Do not claim a successful accounting boundary for an abnormal path.
    gdb.execute("continue")
    require(not gdb.selected_inferior().pid and len(exits) == 1,
            "Inferior exit not observed")
    result_record("RAW_BOUNDARIES_OBSERVED" if normal
                  else "RAW_ABNORMAL_LIFECYCLE_OBSERVED")


def read_bytes(pointer, size):
    require(0 < size <= 4096 and int(pointer), "Invalid buffer")
    return bytes(
        gdb.selected_inferior().read_memory(int(pointer), size)
    ).hex()


def mask(value, size):
    impl = unwrap(value)["_M_impl"]
    first = impl["_M_start"]
    last = impl["_M_finish"]
    start = int(first["_M_offset"])

    count = (
        (int(last["_M_p"]) - int(first["_M_p"])) * 8
        + int(last["_M_offset"]) - start
    )

    require(count == size, "Byte-enable length differs")

    raw = bytes(
        gdb.selected_inferior().read_memory(
            int(first["_M_p"]),
            (start + count + 7) // 8
        )
    )

    return [
        bool((raw[(start + i) // 8] >> ((start + i) % 8)) & 1)
        for i in range(count)
    ]


def packet(pointer, payload):
    require(int(pointer), "Packet unavailable")

    obj = pointer.dereference()
    req = obj["req"]["_M_ptr"]
    r = req.dereference()
    size = int(obj["size"])

    row = {
        "packet": hex(int(pointer)),
        "packet_id": int(obj["id"]),
        "request": hex(int(req)),
        "cmd": str(obj["cmd"]["cmd"]),
        "addr": int(obj["addr"]),
        "size": size,
        "request_size": int(r["_size"]),
    }

    for key, fn in (
        ("vaddr", lambda: int(r["_vaddr"])),
        ("paddr", lambda: int(r["_paddr"])),
        ("byte_enable",
         lambda: mask(r["_byteEnable"], int(r["_size"]))),
        ("data_hex",
         lambda: read_bytes(obj["data"], size)
         if payload and int(obj["data"]) else None),
    ):
        try:
            row[key] = fn()
        except Exception as error:
            row[key + "_error"] = repr(error)

    return row


def dynptr(value):
    return unwrap(value)["data"]


def memory_main():
    prefix = NAME.rsplit("::", 1)[0]
    initiate = breakpoint(prefix + "::initiateAcc")

    run_inferior()

    while gdb.selected_inferior().pid:
        ctx = context("gem5::minor::Execute::executeMemRefInst")
        target = ident(ctx.dereference()["inst"]["data"])

        if target["pc"] == request["pc"]:
            break

        gdb.execute("continue")

    require(gdb.selected_inferior().pid, "Target initiateAcc not reached")

    word = int(
        gdb.newest_frame().read_var("this")
        .dereference()["machInst"]["instBits"]
    )

    require(
        word == request["word"] and target["micro_pc"] == 0,
        "Target identity differs"
    )

    target["word"] = hex(word)
    save("target", target)

    thread = thread_ptr(ctx)
    isa = isa_binding(thread)
    pid = gdb.selected_inferior().pid
    host = gdb.selected_thread().global_num

    initiate.enabled = False

    def snap(label):
        snapshot(label, thread, isa, target, pid, host)

    def matches(pointer):
        return (
            int(pointer) == int(target["address"], 16)
            and same_id(ident(pointer), target)
        )

    events = []

    def event(kind, **data):
        events.append({
            "order": len(events),
            "kind": kind,
            **data
        })
        save("events", events)

    snap("before-initiate")

    def target_packet(pointer):
        typed = pointer.cast(pointer.dynamic_type)
        obj = typed.dereference()
        tag = str(obj.type.strip_typedefs())

        if "SplitDataRequest" in tag:
            index = int(obj["numIssuedFragments"])
            vec = obj["fragmentPackets"]["_M_impl"]
            first = vec["_M_start"]
            last = vec["_M_finish"]

            require(
                0 <= index < int(last - first),
                "Fragment index unavailable"
            )

            return (first + index).dereference(), index

        require(
            "SingleDataRequest" in tag,
            "Unexpected request type: " + tag
        )

        return obj["packet"], 0

    class SendProbe(gdb.Breakpoint):
        def stop(self):
            try:
                q = gdb.newest_frame().read_var("request")

                if not matches(dynptr(q.dereference()["inst"])):
                    return False

                try:
                    pkt, index = target_packet(q)
                    row = packet(
                        pkt,
                        request["instruction"].startswith("mss.")
                    )

                    event(
                        "send-attempt",
                        request_address=hex(int(q)),
                        parent_request=hex(int(q.dereference()["request"]["_M_ptr"])),
                        split="SplitDataRequest" in str(q.dynamic_type),
                        fragment_index=index,
                        **row
                    )

                except Exception as error:
                    event("send-read-error", error=repr(error))

            except Exception as error:
                event("send-binding-error", error=repr(error))

            return False

    send = SendProbe("gem5::minor::LSQ::tryToSend", internal=True)
    require(not send.pending and len(send.locations) == 1,
            "Send breakpoint not unique")
    event("send-breakpoint", locations=len(send.locations))

    class PushProbe(gdb.Breakpoint):
        def stop(self):
            try:
                f = gdb.newest_frame()
                pointer = dynptr(f.read_var("inst"))

                if not matches(pointer):
                    return False

                size = int(f.read_var("size"))
                is_load = bool(int(f.read_var("isLoad")))

                row = {
                    "target": ident(pointer),
                    "enqueued": not bool(int(pointer.dereference()["inLSQ"])),
                    "is_load": is_load,
                    "addr": int(f.read_var("addr")),
                    "size": size,
                }

                for key, fn in (
                    ("byte_enable",
                     lambda: mask(f.read_var("byte_enable"), size)),
                    ("flags", lambda: str(f.read_var("flags"))),
                    ("store_data_hex",
                     lambda: None if is_load else read_bytes(
                         f.read_var("data"), size
                     )),
                ):
                    try:
                        row[key] = fn()
                    except Exception as error:
                        row[key + "_error"] = repr(error)

                event("push-request", **row)

            except Exception as error:
                event("push-error", error=repr(error))

            return False

    push = PushProbe(
        "gem5::minor::LSQ::pushRequest",
        internal=True
    )

    require(
        not push.pending and len(push.locations) == 1,
        "Push breakpoint not unique"
    )

    fault = finish_value()
    push.enabled = False

    require("executeMemRefInst" in frame(), "Initiate return frame differs")
    require(
        matches(ctx.dereference()["inst"]["data"]),
        "Initiate return target differs"
    )

    snap("after-initiate")
    event("after-initiate")

    save(
        "initiate-return",
        fault_return(fault) if fault is not None
        else {"error": "Typed Fault unavailable"}
    )

    complete = breakpoint(prefix + "::completeAcc")

    single = breakpoint(
        "gem5::minor::LSQ::SingleDataRequest::retireResponse"
    )

    split = breakpoint(
        "gem5::minor::LSQ::SplitDataRequest::retireResponse"
    )

    account = breakpoint(ACCOUNT)

    stops = (complete, single, split, account)

    responses = []
    accounted = False
    completed = False
    is_load = request["instruction"].startswith("mls.")

    def finish_phase():
        for b in stops:
            b.enabled = False

        value = finish_value()

        for b in stops:
            b.enabled = True

        return value

    while gdb.selected_inferior().pid:
        gdb.execute("continue")

        if not gdb.selected_inferior().pid:
            break

        f = gdb.newest_frame()
        name = frame()

        if name == prefix + "::completeAcc":
            c = context("gem5::minor::Execute::handleMemResponse")

            if not matches(c.dereference()["inst"]["data"]):
                continue

            require(int(thread_ptr(c)) == int(thread), "Thread differs")

            require(not completed, "Repeated target completion")
            snap("before-complete")
            event("before-complete")

            # The caller owns the original LSQ request and its aggregate
            # packet. A split access need not reuse any fragment packet ID.
            response = f.older().read_var("response")
            require(matches(dynptr(response.dereference()["inst"])),
                    "Completion LSQ target differs")
            parent = response.dereference()
            binding = packet(parent["packet"], is_load)
            binding["request_address"] = hex(int(response))
            binding["parent_request"] = hex(int(parent["request"]["_M_ptr"]))
            binding["split"] = "SplitDataRequest" in str(response.dynamic_type)
            save("completion-binding", binding)
            try:
                row = packet(f.read_var("pkt"), is_load)
                row["source"] = "completeAcc::pkt"
            except Exception as error:
                row = packet(parent["packet"], is_load)
                row["source"] = "handleMemResponse::response->packet"
                row["direct_read_error"] = repr(error)
            save("completion-packet", row)

            value = finish_phase()

            require("handleMemResponse" in frame(), "Complete return frame differs")
            require(
                matches(c.dereference()["inst"]["data"]),
                "Complete return target differs"
            )

            snap("after-complete")

            save(
                "complete-return",
                fault_return(value) if value is not None
                else {"error": "Typed Fault unavailable"}
            )

            completed = True
            event("after-complete")

        elif "retireResponse" in name:
            q = f.read_var("this")
            q = gdb.Value(int(q)).cast(q.type)

            if not matches(dynptr(q.dereference()["inst"])):
                continue

            pp = f.read_var(
                "packet_" if "SingleDataRequest" in name
                else "response"
            )

            try:
                row = packet(pp, is_load)
            except Exception as error:
                row = {"error": repr(error)}

            row["request_address"] = hex(int(q))
            row["parent_request"] = hex(int(q.dereference()["request"]["_M_ptr"]))
            row["state_before"] = str(q.dereference()["state"])
            row["state_before_value"] = int(q.dereference()["state"])

            save("response-entry-" + str(len(responses)), row)

            # retireResponse is void in the locked LSQ implementation.
            finish_phase()

            require("recvTimingResp" in frame(), "Response return frame differs")

            row["state_after"] = str(q.dereference()["state"])
            row["state_after_value"] = int(q.dereference()["state"])

            responses.append(row)
            save("responses", responses)
            event("response", **row)

        elif name == ACCOUNT:
            if not matches(dynptr(f.read_var("inst"))):
                continue

            require(not accounted, "Repeated target accounting")
            save("accounting-id", dyn_from_frame())
            snap("commit-accounting-entry")
            accounted = True
            event("commit-accounting-entry")

        else:
            raise RuntimeError("Unexpected stop: " + name)

        if (completed and accounted and responses
                and responses[-1].get("state_after_value") == 10):
            # A store can be accounted before its final response.
            for b in (*stops, send):
                b.enabled = False

    required = (
        "target",
        "before-initiate",
        "after-initiate",
        "initiate-return",
        "before-complete",
        "after-complete",
        "complete-return",
        "completion-packet",
        "completion-binding",
        "accounting-id",
        "events",
        "commit-accounting-entry",
        "responses",
    )

    missing = [
        name for name in required
        if not (out / (name + ".json")).is_file()
    ]

    require(not missing and len(exits) == 1 and completed and accounted,
            "Memory lifecycle missing: " + ", ".join(missing))
    result_record(
        "RAW_MEMORY_BOUNDARIES_OBSERVED",
        completed=completed,
        accounted=accounted,
        responses=len(responses),
        missing_records=missing,
        inferior_exit_observed=len(exits) == 1
    )


def main():
    configure()
    if request["instruction"].startswith(("mls.", "mss.")):
        memory_main()
    else:
        register_main()


try:
    main()
except Exception as error:
    traceback.print_exc()
    result_record("OBSERVATION_BLOCKED", error=str(error))
    if gdb.selected_inferior().pid:
        gdb.execute("kill")
    gdb.execute("quit 2")
