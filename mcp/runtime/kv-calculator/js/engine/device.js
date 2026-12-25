/* device.js — 移植自 kv-cache-analyse/scripts/device_topology.py
   物理卡数 → 并行 world_size(dies/devices)映射。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});

  // Atlas 800I A3:每物理卡 2 die(ASCEND_RT_VISIBLE_DEVICES 成对);
  // A2:卡数即设备数;A5(Ascend950):单 die。
  const DIES_PER_CARD = { A3: 2, A2: 1, A5: 1 };

  /** 从 'A3' / 'Atlas 800I A3' / '950PR' 等提取 A2/A3/A5 家族 token。 */
  function normalizeDeviceFamily(deviceType) {
    if (!deviceType) return null;
    const text = String(deviceType).trim().toUpperCase();
    const m = text.match(/\bA[235]\b|\bA[235](?:[-_ ]?(?:PR|DT))\b/);
    if (m) return m[0].slice(0, 2);
    if (text.replace(/ /g, "").includes("950")) return "A5";
    return null;
  }

  /** 设备规范键 = 下拉框显示名(A2 / A3 / 950PR / 950DT)。
   *  不再产出 a2/a3/a5/a5-dt 别名:所有表一律以显示名为键。 */
  function deviceHbmKey(deviceType) {
    if (!deviceType) return null;
    const text = String(deviceType).trim().toUpperCase().replace(/ /g, "");
    const family = normalizeDeviceFamily(text);
    if (family === "A5") {
      if (text.includes("950DT") || /\bA5[-_]?DT\b/.test(text) || text.endsWith("DT")) {
        return "950DT";
      }
      return "950PR";
    }
    return family || null;   // "A2" / "A3"
  }

  function diesPerCard(deviceType) {
    const family = normalizeDeviceFamily(deviceType);
    if (family === null) return 1;
    return dget_(DIES_PER_CARD, family, 1);
  }
  function dget_(obj, k, fb) {
    return k in obj ? obj[k] : fb;
  }

  /** 物理卡数 → DP/TP world_size。A3: world = 卡数×2;其余 world = 卡数。 */
  function resolveWorldSize(numCards, deviceType) {
    if (!(numCards > 0)) {
      throw new Error(`num_cards must be positive, got ${numCards}`);
    }
    const dpc = diesPerCard(deviceType);
    const world = Math.trunc(numCards) * dpc;
    return {
      num_cards: Math.trunc(numCards),
      device_type: deviceType,
      device_family: normalizeDeviceFamily(deviceType),
      dies_per_card: dpc,
      world_size: world,
    };
  }

  KVC.device = { DIES_PER_CARD, normalizeDeviceFamily, deviceHbmKey, diesPerCard, resolveWorldSize };
})(globalThis);
