"""Knowledge base used to turn attributions into operator-readable evidence chains (Janus anomaly families)."""

FAULT_KB = {
    "LEVEL_FLIP": {
        "description": "A log record's severity contradicts its content (e.g. a routine procedure step logged as "
                       "ERROR, or a failure logged as INFO), so severity-based alarming is misled.",
        "reference": "Open5GS logging (lib/core/ogs-log); 3GPP TS 23.502 procedure semantics of the message",
        "actions": "Check the emitting module/source file for wrong log level, a patched build, or a misbehaving NF "
                   "instance; correlate with neighbouring NF logs for a real failure.",
    },
    "TIMESTAMP_SKEW": {
        "description": "Records are out of chronological order or shifted (e.g. by days), indicating clock drift, "
                       "NTP/PTP problems in the cluster, or replayed/forged log entries.",
        "reference": "Kubernetes node time sync (NTP/chrony); 3GPP TS 23.502 procedure ordering",
        "actions": "Verify node clock synchronisation and pod restarts; check log shipping/buffering; treat skewed "
                   "records as suspicious for security forensics.",
    },
    "RANGE_FUZZ": {
        "description": "A numeric protocol or counter field lies outside its valid range (e.g. impossible UE count, "
                       "PDU session id, cause value), indicating corrupted state or malformed signalling.",
        "reference": "3GPP TS 24.501 (NAS IE ranges), TS 29.500/29.571 (SBI data types), TS 38.413 (NGAP IEs)",
        "actions": "Inspect the referenced message/IE, the peer that sent it (gNB/UE/NF) and NF context counters; "
                   "consider fuzzing/attack traffic or memory corruption.",
    },
    "IDENTIFIER_CONFLICT": {
        "description": "Subscriber/session identifiers are inconsistent within one procedure (different IMSI/SUPI, "
                       "NF instance UUID or IP for the same context), pointing to context mix-up or spoofing.",
        "reference": "3GPP TS 23.003 (identifiers), TS 33.501 (SUPI/SUCI privacy), TS 23.502 (UE context handling)",
        "actions": "Trace the UE context across AMF/SMF/UDM logs, check for duplicate registrations, stale contexts "
                   "after failover, or identity spoofing.",
    },
}
