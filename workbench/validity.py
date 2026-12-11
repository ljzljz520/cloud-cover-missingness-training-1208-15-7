"""字段有效性时间线:区分真实零值、缺报、缓存重发、整站撤回与约定生效步。"""

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_STALE = "stale"
STATUS_PENDING = "pending"

STATUS_LABELS = {
    STATUS_OK: "有效",
    STATUS_MISSING: "缺报",
    STATUS_STALE: "缓存重发",
    STATUS_PENDING: "待生效",
    "disabled": "通道已切",
    "withdrawn": "已撤回",
}


class Timeline:
    """由通道事件推导每个电站每个字段在任意步上的有效性。"""

    def __init__(self, events):
        self._field_events = {}
        self._withdraw = {}
        for e in events:
            station = e["station"]
            if e["event"] == "withdrawn":
                self._withdraw[station] = e["step"]
            else:
                key = (station, e["field"])
                self._field_events.setdefault(key, []).append(e)
        for evs in self._field_events.values():
            evs.sort(key=lambda e: e["step"])

    def station_active(self, station, step):
        w = self._withdraw.get(station)
        return w is None or step < w

    def withdrawn_step(self, station):
        return self._withdraw.get(station)

    def field_status(self, station, field, step):
        """返回 (status, reason)。非 'ok' 一律视为无效。"""
        status = STATUS_OK
        reason = ""
        for e in self._field_events.get((station, field), []):
            if e["step"] > step:
                break
            kind = e["event"]
            if kind == "missing":
                status, reason = STATUS_MISSING, "云量字段缺报"
            elif kind == "stale":
                status, reason = STATUS_STALE, "同通道重发昨日缓存"
            elif kind == "recovered":
                eff = e["effective_step"]
                if step >= eff:
                    status, reason = STATUS_OK, "云量已恢复"
                else:
                    status, reason = STATUS_PENDING, "已到报,待约定生效步 %d" % eff
        return status, reason

    def field_valid(self, station, field, step):
        return self.field_status(station, field, step)[0] == STATUS_OK

    def station_fields(self, station, step, features, cloud_enabled):
        """供界面展示:每个字段当前是否有效及原因。"""
        out = {}
        active = self.station_active(station, step)
        for f in features:
            if f == "cloud" and not cloud_enabled:
                out[f] = {"valid": False, "status": "disabled",
                          "reason": "云量特征通道已切掉"}
                continue
            if not active:
                out[f] = {"valid": False, "status": "withdrawn",
                          "reason": "电站已撤回"}
                continue
            status, reason = self.field_status(station, f, step)
            out[f] = {"valid": status == STATUS_OK, "status": status,
                      "reason": reason or "有效"}
        return out

    def sample_valid(self, obs, step, features, cloud_enabled):
        """样本可进入训练批次的条件:电站未撤回且所有启用字段在该步有效。"""
        if not self.station_active(obs["station"], step):
            return False
        for f in features:
            if f == "cloud" and not cloud_enabled:
                continue
            if not self.field_valid(obs["station"], f, step):
                return False
        delivered = obs.get("field_status", {})
        for f in features:
            if f == "cloud" and not cloud_enabled:
                continue
            if delivered.get(f, STATUS_OK) != STATUS_OK:
                return False
        return True
