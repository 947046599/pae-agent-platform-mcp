function normUtil(cell, kind) {
  if (!cell) return { v: null, n: 0 };
  if (kind === "time") return { v: cell.sum, n: cell.n };
  return { v: cell.ws > 0 ? cell.wsum / cell.ws : null, n: cell.n };
}

export function createProfilingAggregator({ csv, map, minStart, sem, t0 = null, t1 = null, filter = "" }) {
  const shapeCap = (sem?.ui && sem.ui.maxShapeLen) || 300;
  const utilDefs = sem?.utilCols || null;
  const present = [];
  if (utilDefs) {
    for (const column of utilDefs.tableCols) {
      if (column.kind && map.has(column.key)) present.push(column.key);
    }
  }
  const groups = Object.create(null);
  const order = [];
  const needle = String(filter || "").trim().toLowerCase();
  const nameKey = map.has("name");
  const shapeKey = map.has("shapes");
  const startKey = map.has("start");
  const durationKey = map.has("dur");

  function getGroup(name, shapes) {
    const key = name + "\0" + shapes;
    let group = groups[key];
    if (!group) {
      group = {
        name,
        shapes,
        count: 0,
        durTotal: 0,
        missDur: 0,
        avgN: 0,
        util: Object.create(null),
      };
      groups[key] = group;
      order.push(group);
    }
    return group;
  }

  function matchesFilter(row, name, shapes) {
    if (!needle) return true;
    if (String(name || "").toLowerCase().includes(needle)) return true;
    return shapeKey && String(shapes || "").toLowerCase().includes(needle);
  }

  function add(row) {
    if (!row) return;
    const name = nameKey ? map.getTrim(row, "name") : null;
    if (name === null || name === undefined || name === "") return;
    let shapes = shapeKey ? (map.getTrim(row, "shapes") || "") : "";
    if (!matchesFilter(row, name, shapes)) return;
    if (shapes.length > shapeCap) shapes = shapes.slice(0, shapeCap) + "…";

    let relativeStart = null;
    if (startKey) {
      const absoluteStart = csv.num(map.get(row, "start"));
      if (absoluteStart !== null) relativeStart = absoluteStart - (Number(minStart) || 0);
    }
    if (t0 !== null || t1 !== null) {
      if (relativeStart === null) return;
      if (t0 !== null && relativeStart < t0) return;
      if (t1 !== null && relativeStart > t1) return;
    }

    const duration = durationKey ? csv.num(map.get(row, "dur")) : null;
    const group = getGroup(name, shapes);
    group.count++;
    if (duration !== null) {
      group.durTotal += duration;
      group.avgN++;
    } else {
      group.missDur++;
    }
    if (!utilDefs || !utilDefs.kindOf) return;
    for (const key of present) {
      const value = csv.num(map.get(row, key));
      if (value === null) continue;
      const kind = utilDefs.kindOf(key);
      const cell = group.util[key] || (group.util[key] = { sum: 0, n: 0, ws: 0, wsum: 0 });
      if (kind === "time") {
        cell.sum += value;
        cell.n++;
      } else {
        const weight = duration !== null ? duration : 0;
        cell.wsum += value * weight;
        cell.ws += weight;
        cell.n++;
      }
    }
  }

  function finish() {
    const defs = utilDefs ? utilDefs.tableCols : [];
    order.sort((left, right) => right.durTotal - left.durTotal || right.count - left.count);
    const totals = {
      count: 0,
      durTotal: 0,
      missDur: 0,
      avgN: 0,
      util: Object.create(null),
    };
    for (const group of order) {
      group.avg = { v: group.count ? group.durTotal / group.count : null, n: group.count };
      for (const column of defs) {
        if (!column.kind) continue;
        const cell = group.util[column.key];
        group.util[column.key] = normUtil(cell, column.kind);
        const totalCell = totals.util[column.key] || (totals.util[column.key] = { sum: 0, n: 0, ws: 0, wsum: 0 });
        if (cell) {
          if (column.kind === "time") {
            totalCell.sum += cell.sum;
            totalCell.n += cell.n;
          } else {
            totalCell.wsum += cell.wsum;
            totalCell.ws += cell.ws;
            totalCell.n += cell.n;
          }
        }
      }
      totals.count += group.count;
      totals.durTotal += group.durTotal;
      totals.missDur += group.missDur;
      totals.avgN += group.avgN;
    }
    totals.avg = { v: totals.count ? totals.durTotal / totals.count : null, n: totals.count };
    for (const column of defs) {
      if (!column.kind) continue;
      totals.util[column.key] = normUtil(totals.util[column.key], column.kind);
    }
    return { nRows: totals.count, groups: order, totals, present, cols: defs };
  }

  return { add, finish };
}
