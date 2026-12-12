"""Adapter to execute unmodified MQSim on Mosaic SSD I/O traces for physical WAF/GC evaluation.

Uses the verified enterprise all-TLC 8-channel XML configuration (2,304 MiB physical /
1,792 MiB logical, OP = 22.2%, 3,000 P/E, 8 KiB page, 1 MiB erase block) and supports
single-stream or multi-stream (type-split / role / co-invalidation) placement on TLC.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
from collections import defaultdict


MQSIM_BIN = Path(__file__).resolve().parents[2] / "simulators" / "MQSim" / "MQSim"
BASE_TLC_SSD_XML = Path(__file__).resolve().parents[2] / "configs" / "ssd_tlc_multistream.xml"

OP_CODES = {"WRITE": 0, "READ": 1, "TRIM": 2}
MAX_NVME_SECTORS = 65_535
SECTOR_BYTES = 512


@dataclass(frozen=True)
class MQSimPhysicalResult:
    run_name: str
    host_write_bytes: int
    host_read_bytes: int
    requested_trim_bytes: int
    effective_trimmed_bytes: int
    nand_programmed_bytes: int
    device_waf: float
    gc_execution_count: int
    gc_page_read_count: int
    gc_page_program_count: int
    total_block_erases: int
    max_block_erase_count: int
    logical_capacity_bytes: int
    physical_capacity_bytes: int
    pe_cycle_limit: int
    num_flows: int

    def to_dict(self) -> dict:
        return {
            "run_name": self.run_name,
            "num_flows": self.num_flows,
            "host_write_mib": round(self.host_write_bytes / (1024**2), 3),
            "host_read_mib": round(self.host_read_bytes / (1024**2), 3),
            "effective_trimmed_mib": round(self.effective_trimmed_bytes / (1024**2), 3),
            "nand_programmed_mib": round(self.nand_programmed_bytes / (1024**2), 3),
            "device_waf": round(self.device_waf, 4),
            "gc_executions": self.gc_execution_count,
            "gc_page_programs": self.gc_page_program_count,
            "total_block_erases": self.total_block_erases,
            "max_block_erase": self.max_block_erase_count,
        }


def run_mqsim_tlc(
    ssd_events: list[tuple[int, str, int, int, int]],
    work_dir: Path,
    run_name: str,
    window_ns: int = 21_600_000_000_000,
    relay_count: int = 1,
    ssd_xml_template: Path = BASE_TLC_SSD_XML,
    timeout_s: int = 180,
) -> MQSimPhysicalResult:
    """Write dependency-ordered MQSim trace files, execute unmodified MQSim, and parse TLC pool stats."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if not ssd_events:
        return MQSimPhysicalResult(
            run_name=run_name,
            host_write_bytes=0,
            host_read_bytes=0,
            requested_trim_bytes=0,
            effective_trimmed_bytes=0,
            nand_programmed_bytes=0,
            device_waf=1.0,
            gc_execution_count=0,
            gc_page_read_count=0,
            gc_page_program_count=0,
            total_block_erases=0,
            max_block_erase_count=0,
            logical_capacity_bytes=3670016 * 512,
            physical_capacity_bytes=2304 * 1024 * 1024,
            pe_cycle_limit=3000,
            num_flows=0,
        )

    # Normalize timestamps to start at 0 ns so MQSim measurement window [0, window_ns] captures all I/O
    t0 = min(ev[0] for ev in ssd_events)
    max_t = max(ev[0] - t0 for ev in ssd_events)
    period_ns = max(window_ns, max_t + 1_000_000_000)
    meas_end = period_ns * relay_count

    # Unroll relay_count directly into the trace (DWPDSIM_DEPENDENCY_V1 requires XML Relay_Count=1)
    if relay_count > 1:
        unrolled: list[tuple[int, str, int, int, int]] = []
        for rep in range(relay_count):
            offset = rep * period_ns
            for ts_ns, op, sid, start_lba, sectors in ssd_events:
                unrolled.append((ts_ns - t0 + offset, op, sid, start_lba, sectors))
        events_to_emit = unrolled
        t0_emit = 0
    else:
        events_to_emit = ssd_events
        t0_emit = t0

    # Patch Measurement_End_Time_Ns in local copy of ssdconfig.xml
    tree = ET.parse(ssd_xml_template)
    root = tree.getroot()
    end_el = root.find("Device_Parameter_Set/Measurement_End_Time_Ns")
    if end_el is not None:
        end_el.text = str(meas_end)
    ssd_xml = work_dir / "ssdconfig.xml"
    tree.write(ssd_xml, encoding="us-ascii", xml_declaration=True)

    # Partition events by stream_id (up to 7 TLC flows; all IO flows set Pool_ID="tlc")
    by_stream: dict[int, list[tuple[int, int, int, int, int, str]]] = defaultdict(list)
    # Track exact per-8KiB-page (16-sector) hazard dependencies so ANY overlapping
    # extent (even across differently sized coalesced objects) is strictly ordered!
    last_mut: dict[int, int] = {}
    readers: dict[int, set[int]] = {}
    req_id = 0

    for ts_ns, op, stream_id, start_lba, sectors in events_to_emit:
        rel_ts = max(0, ts_ns - t0_emit)
        rem = sectors
        lba = start_lba
        prev_chunk = None
        while rem > 0:
            cnt = min(rem, MAX_NVME_SECTORS)
            rid = req_id
            req_id += 1
            p0 = lba // 16
            p1 = (lba + cnt + 15) // 16
            deps: set[int] = set()
            if op == "READ":
                for p in range(p0, p1):
                    lm = last_mut.get(p)
                    if lm is not None:
                        deps.add(lm)
                    rset = readers.get(p)
                    if rset is None:
                        readers[p] = {rid}
                    else:
                        rset.add(rid)
            else:
                for p in range(p0, p1):
                    lm = last_mut.get(p)
                    if lm is not None:
                        deps.add(lm)
                    rset = readers.pop(p, None)
                    if rset:
                        deps.update(rset)
                    last_mut[p] = rid
            if prev_chunk is not None:
                deps.add(prev_chunk)
            deps.discard(rid)
            dep_str = ",".join(str(d) for d in sorted(deps)) if deps else "-1"
            by_stream[stream_id].append((rel_ts, lba, cnt, OP_CODES[op], rid, dep_str))
            prev_chunk = rid
            lba += cnt
            rem -= cnt

    # Limit to <= 7 streams (MQSim MAX_MQSIM_FLOWS=8)
    sorted_sids = sorted(by_stream.keys())
    if len(sorted_sids) > 7:
        merged: dict[int, list] = defaultdict(list)
        for sid, cmds in by_stream.items():
            merged[sid % 7].extend(cmds)
        for k in merged:
            merged[k].sort(key=lambda x: (x[0], x[4]))
        by_stream = merged
        sorted_sids = sorted(by_stream.keys())

    # Write per-stream trace files and workload.xml
    w_root = ET.Element("MQSim_IO_Scenarios")
    scenario = ET.SubElement(w_root, "IO_Scenario")
    for sid in sorted_sids:
        t_path = work_dir / f"flow_tlc_s{sid}.trace"
        with open(t_path, "w", encoding="utf-8") as f:
            for rel_ts, lba, cnt, op_c, rid, dep_s in by_stream[sid]:
                f.write(f"{rel_ts} 0 {lba} {cnt} {op_c} {rid} {dep_s}\n")
        el = ET.SubElement(scenario, "IO_Flow_Parameter_Set_Trace_Based")
        for k, v in (
            ("Priority_Class", "HIGH"),
            ("Device_Level_Data_Caching_Mode", "TURNED_OFF"),
            ("Pool_ID", "tlc"),
            ("Initial_Occupancy_Percentage", "0"),
            ("File_Path", str(t_path.resolve())),
            ("Trace_Format", "DWPDSIM_DEPENDENCY_V1"),
            ("Percentage_To_Be_Executed", "100"),
            ("Relay_Count", "1"),
            ("Time_Unit", "NANOSECOND"),
        ):
            ET.SubElement(el, k).text = v

    ET.indent(w_root, space="  ")
    workload_xml = work_dir / "workload.xml"
    ET.ElementTree(w_root).write(workload_xml, encoding="us-ascii", xml_declaration=True)

    # Execute MQSim
    cmd = [str(MQSIM_BIN), "-i", str(ssd_xml), "-w", str(workload_xml)]
    proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"MQSim failed ({proc.returncode}): {proc.stderr[-800:]}\n{proc.stdout[-800:]}")

    res_xml = work_dir / "workload_scenario_1.xml"
    if not res_xml.exists():
        raise RuntimeError(f"MQSim did not produce {res_xml}")

    r_root = ET.parse(res_xml).getroot()
    tlc_el = None
    for pel in r_root.findall("SSDDevice/SSDDevice.Pool"):
        if pel.attrib.get("ID") == "tlc":
            tlc_el = pel
            break
    if tlc_el is None:
        raise RuntimeError("MQSim output missing tlc pool statistics")

    def gi(attr: str) -> int:
        return int(tlc_el.attrib[attr])

    host_w = gi("Host_Write_Bytes")
    nand_p = gi("Measurement_Flash_Programmed_Bytes")
    if nand_p == 0:
        nand_p = gi("Flash_Program_Command_Count") * 8192
    waf = (nand_p / host_w) if host_w > 0 else 1.0

    return MQSimPhysicalResult(
        run_name=run_name,
        host_write_bytes=host_w,
        host_read_bytes=gi("Host_Read_Bytes"),
        requested_trim_bytes=gi("Requested_Trim_Bytes"),
        effective_trimmed_bytes=gi("Effective_Trimmed_Bytes"),
        nand_programmed_bytes=nand_p,
        device_waf=waf,
        gc_execution_count=gi("GC_Execution_Count"),
        gc_page_read_count=gi("GC_Page_Read_Count"),
        gc_page_program_count=gi("GC_Page_Program_Count"),
        total_block_erases=gi("Total_Block_Erase_Count"),
        max_block_erase_count=gi("Max_Block_Erase_Count"),
        logical_capacity_bytes=gi("Logical_Capacity_Bytes"),
        physical_capacity_bytes=gi("Physical_Capacity_Bytes"),
        pe_cycle_limit=gi("PE_Cycle_Limit"),
        num_flows=len(sorted_sids),
    )
