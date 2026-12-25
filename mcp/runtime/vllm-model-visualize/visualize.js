(function () {
  'use strict';

  var KIND = { tensor: 'TENSOR', weight: 'WEIGHT', op: 'OP', fusion: 'FUSION', cache: 'CACHE' };
  var FILL = {
    tensor: { fill: '#e7f6df', stroke: '#c5e0b4', ink: '#2f6b45' },
    weight: { fill: '#f6ead2', stroke: '#e4cf9e', ink: '#7a5a22' },
    op: { fill: '#fff2ac', stroke: '#ead56a', ink: '#6a5a16' },
    fusion: { fill: '#fbe7e6', stroke: '#f0c9c7', ink: '#8a4548' },
    cache: { fill: '#e3eef8', stroke: '#b5cbe4', ink: '#2a5278' },
    plus: { fill: '#ffffff', stroke: '#d5ddd6', ink: '#8b948c' }
  };

  var paperGraph = null;

  function models() {
    return (window.PAE_VLLM_MODELS || []).slice();
  }

  function cmpVer(a, b) {
    var as = String(a).split('.');
    var bs = String(b).split('.');
    var n = Math.max(as.length, bs.length);
    for (var i = 0; i < n; i++) {
      var av = parseInt(as[i] || '0', 10);
      var bv = parseInt(bs[i] || '0', 10);
      if (av !== bv) return bv - av;
    }
    return 0;
  }

  function versionsOf(family) {
    return (family.versions || []).slice().sort(function (a, b) {
      return cmpVer(a.id, b.id);
    });
  }

  function resolve(family, versionId) {
    var versions = versionsOf(family);
    var version = versions[0] || null;
    for (var i = 0; i < versions.length; i++) {
      if (versions[i].id === versionId) version = versions[i];
    }
    var graph = version && family.graphs ? family.graphs[version.graph] : null;
    return { family: family, version: version, versions: versions, graph: graph };
  }

  function softBreak(s) {
    return esc(s).replace(/([/._])/g, '$1<wbr>');
  }

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  var state = {
    modelId: document.body.dataset.model || '',
    versionId: document.body.dataset.version || '',
    section: 0,
    module: null,
    node: null,
    attn: null,
    open: null,
    stack: [],
    focus: null,
    end: null
  };

  function openedFusion(cur) {
    if (!state.open || !cur) return null;
    var node = findNode(cur.graph.modules[state.open.modId], state.open.id);
    var stack = state.stack || [];
    for (var i = 0; i < stack.length; i++) {
      if (!node || !node.inner) return null;
      var next = null;
      for (var j = 0; j < node.inner.nodes.length; j++) {
        if (node.inner.nodes[j].id === stack[i]) next = node.inner.nodes[j];
      }
      node = next;
    }
    return node;
  }

  function current() {
    var list = models();
    var family = list[0] || null;
    for (var i = 0; i < list.length; i++) {
      if (list[i].id === state.modelId) family = list[i];
    }
    if (!family) return null;
    return resolve(family, state.versionId);
  }

  function sectionAt(graph) {
    var sections = graph && graph.sections || [];
    if (!sections.length) return null;
    if (state.section == null || state.section < 0 || state.section >= sections.length) state.section = 0;
    return sections[state.section];
  }

  function findNode(mod, id) {
    if (!mod) return null;
    for (var i = 0; i < mod.nodes.length; i++) {
      if (mod.nodes[i].id === id) return mod.nodes[i];
    }
    return mod.nodes[0];
  }

  function layerSpan(sec) {
    var a = sec.from + 1;
    var b = sec.to + 1;
    return a === b ? 'L' + a : 'L' + a + '–L' + b;
  }

  function opLine(mod) {
    if (!mod) return '';
    return mod.nodes.filter(function (n) { return n.kind === 'op'; }).map(function (n) { return n.name; }).join(' · ');
  }

  function bookCaption(mod) {
    var summary = mod && mod.summary ? mod.summary : '';
    var ops = opLine(mod);
    if (summary && ops) return summary + ' ' + ops;
    return summary || ops;
  }

  function bookBtn(b) {
    var on = state.end === b.id ? ' is-on' : '';
    return '<button type="button" class="book' + on + '" data-end="' + esc(b.id) + '"><b>' + esc(b.label) + '</b></button>';
  }

  function pipe(cur) {
    var g = cur.graph;
    var html = '<div class="pipe">';
    (g.bookends && g.bookends.head || []).forEach(function (b) {
      html += bookBtn(b) + '<span class="chev">›</span>';
    });
    g.sections.forEach(function (sec, i) {
      var on = !state.end && i === state.section ? ' is-on' : '';
      html += '<button type="button" class="pill' + on + '" data-section="' + i + '"><b>' + layerSpan(sec) + '</b></button>';
      html += '<span class="chev">›</span>';
    });
    (g.bookends && g.bookends.tail || []).forEach(function (b, i) {
      if (i) html += '<span class="chev">›</span>';
      html += bookBtn(b);
    });
    html += '</div>';
    return html;
  }

  function legend() {
    return '<div class="legend"><span><i class="t"></i>TENSOR</span><span><i class="w"></i>WEIGHT</span><span><i class="o"></i>OP</span><span><i class="f"></i>FUSION</span><span><i class="c"></i>CACHE</span></div>';
  }

  function box(id, kind, rec, modId, x, y, w, h, title) {
    return {
      id: id,
      kind: kind,
      rec: rec,
      modId: modId,
      x: x,
      y: y,
      w: w,
      h: h,
      title: title || (rec ? rec.name : ''),
      sub: rec ? rec.shape : ''
    };
  }

  function columnScene(pack, modId, prefix) {
    var H = 62;
    var pitchY = 112;
    var maxCol = 0;
    var maxRow = 0;
    pack.nodes.forEach(function (n) {
      maxCol = Math.max(maxCol, n.col || 0);
      maxRow = Math.max(maxRow, n.row || 0);
    });
    var cols = maxCol + 1;
    var pitchX = Math.min(260, Math.floor((1040 - 32) / cols));
    var W = pitchX - 14;
    var x0 = Math.max(16, Math.floor((1040 - cols * pitchX) / 2));
    var nodes = [];
    var byId = {};
    pack.nodes.forEach(function (n) {
      var hh = cardHeight(n.kind, n.name, n.shape, W, H);
      var b = box(prefix + n.id, n.kind, n, modId, x0 + (n.col || 0) * pitchX, 16 + (n.row || 0) * pitchY, W, hh);
      nodes.push(b);
      byId[n.id] = b;
    });
    var edges = [];
    pack.edges.forEach(function (e) {
      var a = byId[e[0]];
      var b = byId[e[1]];
      var route = e[2] || '';
      var land = e[3] || '';
      if (!route) {
        if (Math.abs(a.y - b.y) < 8) route = a.x < b.x ? 'right' : 'left';
        else route = 'down';
      }
      edges.push({ a: a.id, b: b.id, route: route, land: land, sdx: e[5] || 0, tdx: e[4] || 0 });
    });
    return { nodes: nodes, edges: edges, height: 16 + (maxRow + 1) * pitchY + 28, width: 1040 };
  }

  function fusionScene(fusion) {
    return columnScene(fusion.inner, 'fusion-inner', 'i-');
  }

  function layoutBoard() {
    var scene = { nodes: [], edges: [], frames: [], residuals: [], width: 1040, height: 0 };
    return {
      scene: scene,
      add: function (id, kind, record, modId, x, yy, w, h, title) {
        var name = title || (record ? record.name : '');
        var shape = record ? record.shape : '';
        scene.nodes.push(box(id, kind, record, modId, x, yy, w, cardHeight(kind, name, shape, w, h), title));
      },
      link: function (a, b, route, land, sdx, sdy) {
        scene.edges.push({ a: a, b: b, route: route || 'down', land: land || '', sdx: sdx || 0, sdy: sdy || 0 });
      },
      frame: function (ids, title) {
        if (ids && ids.length) scene.frames.push({ ids: ids, title: title });
      },
      residual: function (fromId, toId, into) {
        scene.residuals.push({ from: fromId, to: toId, into: into || 'top' });
      }
    };
  }

  function sceneFor(cur, sec) {
    if (state.end && cur.graph.modules[state.end]) {
      return columnScene(cur.graph.modules[state.end], state.end, 'e-');
    }
    if (state.open) {
      var opened = openedFusion(cur);
      if (opened && opened.inner) return fusionScene(opened);
      state.open = null;
      state.stack = [];
      state.focus = null;
    }
    if (sec && typeof cur.graph.layout === 'function') return cur.graph.layout(sec, layoutBoard());
    return { nodes: [], edges: [], frames: [], residuals: [], height: 40, width: 1040 };
  }

  function lineBudget(w) {
    return Math.max(8, Math.floor((w - 20) / 5.8));
  }

  function titleLines(text, w) {
    var s = text || '';
    var max = Math.max(8, Math.floor((w - 24) / 7.2));
    if (s.length <= max) return [s];
    var cut = s.lastIndexOf('_', max);
    if (cut < 4) cut = max;
    else cut += 1;
    var rest = s.slice(cut);
    if (rest.length > max) rest = rest.slice(0, max - 1) + '…';
    return [s.slice(0, cut), rest];
  }

  function cardHeight(kind, title, shape, w, h) {
    var title2 = titleLines(title || '', w).length > 1;
    var shape2 = (kind === 'tensor' || kind === 'weight') && shapeLines(shape || '', w).length > 1;
    if (title2 && shape2) return Math.max(h, 94);
    if (shape2) return Math.max(h, 80);
    if (title2) return Math.max(h, 78);
    return h;
  }

  function shapeLines(text, w) {
    var rest = text || '';
    var max = lineBudget(w);
    var lines = [];
    while (rest.length > max) {
      var cut = rest.lastIndexOf(',', max);
      if (cut < 4) cut = rest.lastIndexOf(' ', max);
      if (cut < 4) cut = max;
      var take = rest.charAt(cut) === ',' ? cut + 1 : cut;
      lines.push(rest.slice(0, take).trim());
      rest = rest.slice(take).trim();
    }
    if (rest) lines.push(rest);
    return lines.length ? lines : [''];
  }

  function fitLine(s, w) {
    var text = s || '';
    var max = lineBudget(w);
    if (text.length <= max) return text;
    return text.slice(0, max - 1) + '…';
  }

  function isSelected(modId, rec) {
    if (!rec) return false;
    if (state.focus) return modId === 'fusion-inner' && state.focus === rec.id;
    return !!(state.node && state.module === modId && state.node === rec.id);
  }

  function applySelection() {
    if (!paperGraph) return;
    paperGraph.getNodes().forEach(function (cell) {
      var data = cell.getData() || {};
      if (!data.rec) return;
      var on = isSelected(data.modId, data.rec);
      var tone = FILL[data.rec.kind] || FILL.op;
      cell.attr('body/stroke', on ? '#7c6bb5' : tone.stroke);
      cell.attr('body/strokeWidth', on ? 2 : 1);
    });
  }

  function draw(scene) {
    if (paperGraph) {
      paperGraph.dispose();
      paperGraph = null;
    }
    var el = document.getElementById('paper');
    if (!el || !window.X6) return;
    el.style.height = scene.height + 'px';
    var width = scene.width || 760;
    el.style.width = width + 'px';
    if (el.parentNode) el.parentNode.style.width = width + 'px';
    paperGraph = new window.X6.Graph({
      container: el,
      width: width,
      height: scene.height,
      background: { color: 'transparent' },
      interacting: { nodeMovable: false, edgeMovable: false, arrowheadMovable: false },
      connecting: { router: 'normal' },
      mousewheel: { enabled: false },
      panning: false
    });
    function addFrame(ids, title) {
      var box = null;
      ids.forEach(function (id) {
        var n = null;
        for (var i = 0; i < scene.nodes.length; i++) {
          if (scene.nodes[i].id === id) n = scene.nodes[i];
        }
        if (!n) return;
        if (!box) box = { x: n.x, y: n.y, r: n.x + n.w, b: n.y + n.h };
        else {
          box.x = Math.min(box.x, n.x);
          box.y = Math.min(box.y, n.y);
          box.r = Math.max(box.r, n.x + n.w);
          box.b = Math.max(box.b, n.y + n.h);
        }
      });
      if (!box) return;
      var pad = 12;
      var head = 32;
      paperGraph.addNode({
        id: 'frame-' + ids[0],
        shape: 'rect',
        x: box.x - pad,
        y: box.y - head,
        width: box.r - box.x + pad * 2,
        height: box.b - box.y + head + pad,
        zIndex: -1,
        markup: [
          { tagName: 'rect', selector: 'body' },
          { tagName: 'text', selector: 'caption' }
        ],
        attrs: {
          body: {
            fill: 'none',
            stroke: document.documentElement.classList.contains('pae-theme-dark') ? '#3a453f' : '#d5ddd6',
            strokeWidth: 1,
            strokeDasharray: '6 4',
            rx: 14,
            ry: 14,
            pointerEvents: 'none'
          },
          caption: {
            text: title,
            fill: '#5c6b63',
            fontSize: 13,
            fontWeight: 650,
            textAnchor: 'start',
            refX: 14,
            refY: 18
          }
        }
      });
    }
    (scene.frames || []).forEach(function (frame) {
      addFrame(frame.ids, frame.title);
    });
    scene.nodes.forEach(function (n) {
      var tone = FILL[n.kind] || FILL.op;
      var selected = isSelected(n.modId, n.rec);
      if (n.kind === 'label') {
        var lines = String(n.title || '').split('\n');
        var attrs = { body: { fill: 'transparent', stroke: 'transparent' } };
        var markup = [{ tagName: 'rect', selector: 'body' }];
        lines.forEach(function (line, i) {
          markup.push({ tagName: 'text', selector: 'l' + i });
          attrs['l' + i] = {
            text: line,
            fill: '#5c6b63',
            fontSize: 13,
            fontWeight: 650,
            textAnchor: 'start',
            refX: 0,
            refY: 14 + i * 16
          };
        });
        paperGraph.addNode({
          id: n.id,
          shape: 'rect',
          x: n.x,
          y: n.y,
          width: n.w,
          height: n.h,
          markup: markup,
          attrs: attrs
        });
        return;
      }
      if (n.kind === 'plus') {
        paperGraph.addNode({
          id: n.id,
          shape: 'circle',
          x: n.x,
          y: n.y,
          width: n.w,
          height: n.h,
          attrs: {
            body: { fill: tone.fill, stroke: tone.stroke, strokeWidth: 1 },
            label: { text: '+', fill: tone.ink, fontSize: 16, fontWeight: 500 }
          },
          data: { plus: true }
        });
        return;
      }
      var titles = n.lines && n.lines.length ? n.lines : titleLines(n.title, n.w);
      var two = titles.length > 1;
      paperGraph.addNode({
        id: n.id,
        shape: 'rect',
        x: n.x,
        y: n.y,
        width: n.w,
        height: n.h,
        markup: [
          { tagName: 'rect', selector: 'body' },
          { tagName: 'text', selector: 'kicker' },
          { tagName: 'text', selector: 'title' },
          { tagName: 'text', selector: 'title2' },
          { tagName: 'text', selector: 'sub' },
          { tagName: 'text', selector: 'sub2' }
        ],
        attrs: {
          body: {
            fill: tone.fill,
            stroke: selected ? '#7c6bb5' : tone.stroke,
            strokeWidth: selected ? 2 : 1,
            rx: 10,
            ry: 10
          },
          kicker: {
            text: KIND[n.kind] || '',
            fill: tone.ink,
            fontSize: 10,
            fontWeight: 700,
            letterSpacing: 0.4,
            refX: 12,
            refY: 16,
            textAnchor: 'start'
          },
          title: {
            text: titles[0] || '',
            fill: '#243028',
            fontSize: two ? 12 : ((n.title || '').length > 26 ? 11 : 13),
            fontWeight: 650,
            refX: 12,
            refY: 32,
            textAnchor: 'start'
          },
          title2: {
            text: two ? titles[1] : ' ',
            fill: '#243028',
            fontSize: 12,
            fontWeight: 650,
            refX: 12,
            refY: 46,
            textAnchor: 'start'
          },
          sub: {
            text: (n.kind === 'tensor' || n.kind === 'weight') ? (shapeLines(n.sub, n.w)[0] || '') : fitLine(n.sub, n.w),
            fill: '#7d8b82',
            fontSize: 11,
            refX: 12,
            refY: two ? 64 : 50,
            textAnchor: 'start'
          },
          sub2: {
            text: (n.kind === 'tensor' || n.kind === 'weight') ? (shapeLines(n.sub, n.w)[1] || ' ') : ' ',
            fill: '#7d8b82',
            fontSize: 11,
            refX: 12,
            refY: two ? 80 : 66,
            textAnchor: 'start'
          }
        },
        data: { rec: n.rec, modId: n.modId, peers: n.peers || null }
      });
    });
    var FLOW = '#3e6554';
    var WEIGHT_LINE = '#927042';
    function arrow(color) {
      return { name: 'block', width: 9, height: 7, fill: color, stroke: color };
    }
    function kindOf(id) {
      for (var i = 0; i < scene.nodes.length; i++) {
        if (scene.nodes[i].id === id) return scene.nodes[i].kind;
      }
      return '';
    }
    scene.edges.forEach(function (e) {
      var a = paperGraph.getCellById(e.a);
      var b = paperGraph.getCellById(e.b);
      if (!a || !b) return;
      var fromKind = kindOf(e.a);
      var toKind = kindOf(e.b);
      var weightIn = false;
      var tensorIn = false;
      scene.edges.forEach(function (other) {
        if (other.b !== e.b || (other.route || 'down') !== 'down') return;
        var k = kindOf(other.a);
        if (k === 'weight') weightIn = true;
        if (k === 'tensor') tensorIn = true;
      });
      var fromWeight = fromKind === 'weight';
      var color = fromWeight ? WEIGHT_LINE : FLOW;
      var ab = a.getBBox();
      var bb = b.getBBox();
      var route = e.route || 'down';
      var source;
      var target;
      var vertices = [];
      var straight = false;
      if (route === 'skirt') {
        var leaveDx = e.land === 'right' ? 40 : (e.land === 'out' ? -40 : 0);
        var sax = ab.x + ab.width / 2 + leaveDx;
        var sbx = bb.x + bb.width / 2;
        var yLeave = ab.y + ab.height + 16 + (e.sdy || 0);
        var yEnter = bb.y - 16;
        var channel = e.sdx ? e.sdx : (e.land === 'gutter' ? 14 : (e.land === 'right' ? ab.x + ab.width + 18 : (e.land === 'out' ? ab.x - 42 : ab.x - 18)));
        var eastHit = e.land === 'east-u' ? -14 : (e.land === 'east-d' ? 14 : 0);
        if (eastHit) {
          var yHit = bb.y + bb.height / 2 + eastHit;
          vertices = [
            { x: sax, y: yLeave },
            { x: channel, y: yLeave },
            { x: channel, y: yHit },
            { x: bb.x + bb.width, y: yHit }
          ];
          source = { cell: e.a, anchor: { name: 'bottom', args: { dx: leaveDx } } };
          target = { cell: e.b, anchor: { name: 'right', args: { dy: eastHit } } };
        } else {
          var enterX = e.land === 'gutter' ? sbx : (e.land === 'right' ? bb.x + bb.width - 48 : (e.land === 'out' ? bb.x + 22 : bb.x + 36));
          vertices = [
            { x: sax, y: yLeave },
            { x: channel, y: yLeave },
            { x: channel, y: yEnter },
            { x: enterX, y: yEnter }
          ];
          source = { cell: e.a, anchor: { name: 'bottom', args: { dx: leaveDx } } };
          target = { cell: e.b, anchor: { name: 'top', args: { dx: enterX - sbx } } };
        }
      } else if (route === 'down') {
        var ax = ab.x + ab.width / 2 + (e.sdx || 0);
        var dx = 0;
        if (e.land === 'src') dx = ax - (bb.x + bb.width / 2);
        else if (e.tdx) dx = e.tdx;
        else if (weightIn && tensorIn && (toKind === 'op' || toKind === 'fusion')) dx = fromWeight ? 26 : -26;
        var bx = bb.x + bb.width / 2 + dx;
        straight = Math.abs(ax - bx) < 1.5;
        if (!straight) {
          var gapTop = ab.y + ab.height;
          var bus = e.land === 'low' ? bb.y - 18 : gapTop + Math.max(18, (bb.y - gapTop) / 2);
          bus += e.sdy || 0;
          vertices = [{ x: ax, y: bus }, { x: bx, y: bus }];
        }
        source = { cell: e.a, anchor: { name: 'bottom', args: { dx: e.sdx || 0 } } };
        target = { cell: e.b, anchor: { name: 'top', args: { dx: dx } } };
      } else {
        var dy = route === 'left' || route === 'right' ? (e.sdx || 0) : 0;
        var ay = ab.y + ab.height / 2 + dy;
        var by = bb.y + bb.height / 2 + dy;
        straight = Math.abs(ay - by) < 1.5;
        var x1 = route === 'right' ? ab.x + ab.width : ab.x;
        var x2 = route === 'right' ? bb.x : bb.x + bb.width;
        if (!straight) {
          var mid = (x1 + x2) / 2;
          vertices = [{ x: mid, y: ay }, { x: mid, y: by }];
        }
        source = { cell: e.a, anchor: { name: route === 'right' ? 'right' : 'left' } };
        target = { cell: e.b, anchor: { name: route === 'right' ? 'left' : 'right' } };
      }
      paperGraph.addEdge({
        source: source,
        target: target,
        vertices: vertices,
        router: { name: 'normal' },
        connector: straight ? { name: 'normal' } : { name: 'rounded', args: { radius: 6 } },
        attrs: {
          line: {
            stroke: color,
            strokeWidth: 1.8,
            strokeLinecap: 'round',
            strokeLinejoin: 'round',
            strokeDasharray: fromWeight ? '6 4' : 0,
            targetMarker: arrow(color),
            sourceMarker: null
          }
        }
      });
    });
    function nodeById(id) {
      for (var i = 0; i < scene.nodes.length; i++) {
        if (scene.nodes[i].id === id) return scene.nodes[i];
      }
      return null;
    }
    function residualArrow(fromId, toId, into) {
      var from = nodeById(fromId);
      var to = nodeById(toId);
      if (!from || !to) return;
      var railX = 14;
      var yLeave = from.y + from.h / 2;
      var yEnter = into === 'left' ? to.y + to.h / 2 : to.y - 16;
      var xEnter = into === 'left' ? to.x : to.x + to.w / 2;
      var yTarget = into === 'left' ? yEnter : to.y;
      var vertices = [
        { x: railX, y: yLeave },
        { x: railX, y: yEnter }
      ];
      if (into !== 'left') vertices.push({ x: xEnter, y: yEnter });
      paperGraph.addEdge({
        source: { x: from.x, y: yLeave },
        target: { x: xEnter, y: yTarget },
        vertices: vertices,
        router: { name: 'normal' },
        connector: { name: 'rounded', args: { radius: 8 } },
        attrs: {
          line: {
            stroke: FLOW,
            strokeWidth: 1.8,
            strokeLinecap: 'round',
            strokeLinejoin: 'round',
            strokeDasharray: 0,
            targetMarker: arrow(FLOW),
            sourceMarker: null
          }
        }
      });
    }
    (scene.residuals || []).forEach(function (r) {
      residualArrow(r.from, r.to, r.into);
    });
    paperGraph.on('node:click', function (args) {
      var data = args.node.getData() || {};
      if (!data.rec) return;
      if (data.rec.inner) {
        if (data.modId === 'fusion-inner' && state.open) {
          state.stack = state.stack || [];
          state.stack.push(data.rec.id);
        } else {
          state.open = { modId: data.modId, id: data.rec.id };
          state.stack = [];
        }
        state.focus = null;
        state.module = data.modId;
        state.node = data.rec.id;
        state.peers = null;
        paint();
        return;
      }
      if (data.modId === 'fusion-inner') {
        state.focus = data.rec.id;
        state.module = 'fusion-inner';
        state.node = data.rec.id;
        state.peers = null;
      } else {
        state.module = data.modId;
        state.node = data.rec.id;
        state.peers = data.peers || null;
      }
      paintSide(current());
      applySelection();
    });
  }

  function headHtml(sec, cur) {
    if (state.open && cur) {
      var fusion = openedFusion(cur);
      var name = fusion ? fusion.name : '';
      return '<div class="ghead"><div><button type="button" class="back" data-back>返回</button><h2>' + esc(name) + '</h2><p>这一次调用内部的算子。外面的色块仍是这一整个核。</p></div>' + legend() + '</div>';
    }
    if (state.end && cur && cur.graph.modules[state.end]) {
      var endMod = cur.graph.modules[state.end];
      return '<div class="ghead"><div><h2>' + esc(endMod.title) + '</h2><p>' + esc(bookCaption(endMod)) + '</p>' + remarkHtml(cur) + '</div>' + legend() + '</div>';
    }
    return '<div class="ghead"><div><h2>' + layerSpan(sec) + ' 同构</h2><p>' + esc(sec.title) + ' · ' + esc(sec.note) + '</p>' + remarkHtml(cur) + '</div>' + legend() + '</div>';
  }

  function remarkHtml(cur) {
    if (!cur || !cur.graph || !cur.graph.remark) return '';
    return '<p>' + esc(cur.graph.remark) + '</p>';
  }

  function detailHtml(cur) {
    if (state.open && cur) {
      var fusion = openedFusion(cur);
      var picked = fusion;
      if (state.focus && fusion && fusion.inner) {
        for (var j = 0; j < fusion.inner.nodes.length; j++) {
          if (fusion.inner.nodes[j].id === state.focus) picked = fusion.inner.nodes[j];
        }
      }
      if (!picked) {
        return '<div class="empty-side">尚未选择模块<br>点击左侧色块查看 shape、文件和函数。</div>';
      }
      return nodeDetail(picked, cur.graph.shapeTerms);
    }
    if (state.end && cur && !state.node) {
      var endMod = cur.graph.modules[state.end];
      if (endMod) {
        var chips = opLine(endMod).split(' · ').filter(Boolean).map(function (name) {
          return '<span>' + esc(name) + '</span>';
        }).join('');
        return '<div class="side-head"><h2>' + esc(endMod.title) + '</h2></div>' +
          (endMod.summary ? '<p class="lead">' + esc(endMod.summary) + '</p>' : '') +
          (chips ? '<div class="ops">' + chips + '</div>' : '');
      }
    }
    if (!state.module || !state.node || !cur) {
      return '<div class="empty-side">尚未选择模块<br>点击 FUSION 色块查看内部算子，点击其他色块查看 shape、文件和函数。</div>';
    }
    var mod = cur.graph.modules[state.module];
    var pickedOuter = null;
    if (mod) {
      for (var i = 0; i < mod.nodes.length; i++) {
        if (mod.nodes[i].id === state.node) pickedOuter = mod.nodes[i];
      }
    }
    if (!pickedOuter) {
      return '<div class="empty-side">尚未选择模块<br>点击 FUSION 色块查看内部算子，点击其他色块查看 shape、文件和函数。</div>';
    }
    if (state.peers && state.peers.length > 1 && state.peers[0].id === state.node) {
      return groupDetail(state.peers, cur.graph.shapeTerms);
    }
    return nodeDetail(pickedOuter, cur.graph.shapeTerms);
  }

  function groupDetail(recs, terms) {
    var body = '';
    for (var i = 0; i < recs.length; i++) body += nodeDetail(recs[i], terms);
    return body;
  }

  function shapeLegend(shape, terms) {
    if (!shape || !terms || !terms.length) return '';
    var found = [];
    for (var i = 0; i < terms.length; i++) {
      var key = terms[i].key;
      var re = new RegExp('(?:^|[^A-Za-z0-9_])' + key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '(?:$|[^A-Za-z0-9_])');
      var matched = re.exec(shape);
      if (matched) found.push({ at: matched.index, key: key, text: terms[i].text });
    }
    found.sort(function (a, b) { return a.at - b.at; });
    if (!found.length) return '';
    var rows = '';
    for (var j = 0; j < found.length; j++) {
      rows += '<tr><th>' + softBreak(found[j].key) + '</th><td>' + esc(found[j].text) + '</td></tr>';
    }
    return '<table class="terms"><caption>形状</caption><tbody>' + rows + '</tbody></table>';
  }

  function profileNames(profile) {
    if (Array.isArray(profile)) {
      return profile.map(function (s) { return String(s).trim(); }).filter(Boolean);
    }
    if (!profile) return [];
    return [String(profile)];
  }

  function profileHtml(profile) {
    var names = profileNames(profile);
    if (!names.length) return { row: '', block: '' };
    var items = names.map(function (name, i) {
      return '<li><span class="idx">' + (i + 1) + '</span><code>' + softBreak(name) + '</code></li>';
    }).join('');
    return {
      row: '',
      block: '<div class="profiles"><div class="profiles-label">Profiling算子名称</div><ol>' + items + '</ol></div>'
    };
  }

  function nodeDetail(picked, terms) {
    var kindName = { tensor: '张量', weight: '权重', op: '算子', fusion: '融合', cache: 'KV Cache' }[picked.kind] || picked.kind;
    var profiles = profileHtml(picked.profile);
    return '<div class="side-head"><h2>' + esc(picked.name) + '</h2><span class="kind">' + esc(kindName) + '</span></div>' +
      (picked.shape ? '<p class="shape">' + esc(picked.shape) + '</p>' + shapeLegend(picked.shape, terms) : '') +
      '<table class="src"><caption>代码</caption><tbody><tr><th>文件</th><td>' + softBreak(picked.file) + '</td></tr><tr><th>函数</th><td>' + softBreak(picked.symbol) + '</td></tr>' +
      profiles.row +
      '</tbody></table>' +
      profiles.block +
      (picked.detail ? '<p class="note">' + esc(picked.detail) + '</p>' : '');
  }

  function paintSide(cur) {
    document.getElementById('side').innerHTML = detailHtml(cur);
  }

  function paint() {
    var cur = current();
    var stage = document.getElementById('stage');
    if (!cur || !cur.graph) {
      stage.innerHTML = '';
      paintSide(null);
      return;
    }
    var sec = sectionAt(cur.graph);
    if (paperGraph) {
      paperGraph.dispose();
      paperGraph = null;
    }
    var scene = sceneFor(cur, sec);
    stage.innerHTML = '<div class="stage-head">' + pipe(cur) + headHtml(sec, cur) + '</div><div class="stage-scroll"><div class="paper-wrap"><div id="paper"></div></div></div>';
    draw(scene);
    paintSide(cur);
  }

  function fillSelects() {
    var list = models();
    var modelSel = document.getElementById('modelSel');
    var verSel = document.getElementById('verSel');
    modelSel.innerHTML = list.map(function (m) {
      return '<option value="' + esc(m.id) + '">' + esc(m.label) + '</option>';
    }).join('');
    if (!state.modelId && list[0]) state.modelId = list[0].id;
    modelSel.value = state.modelId;
    var family = null;
    for (var i = 0; i < list.length; i++) if (list[i].id === state.modelId) family = list[i];
    var versions = family ? versionsOf(family) : [];
    verSel.innerHTML = versions.map(function (v) {
      return '<option value="' + esc(v.id) + '">' + esc(v.id) + '</option>';
    }).join('');
    if (!state.versionId || !versions.some(function (v) { return v.id === state.versionId; })) {
      state.versionId = versions[0] ? versions[0].id : '';
    }
    verSel.value = state.versionId;
  }

  function bind() {
    document.getElementById('modelSel').addEventListener('change', function (e) {
      state.modelId = e.target.value;
      state.versionId = '';
      state.section = 0;
      state.module = null;
      state.node = null;
      state.attn = null;
      state.open = null;
      state.stack = [];
      state.focus = null;
      state.end = null;
      fillSelects();
      paint();
    });
    document.getElementById('verSel').addEventListener('change', function (e) {
      state.versionId = e.target.value;
      state.module = null;
      state.node = null;
      paint();
    });
    document.getElementById('stage').addEventListener('click', function (e) {
      var back = e.target.closest('[data-back]');
      if (back) {
        if (state.stack && state.stack.length) {
          state.stack.pop();
          state.focus = null;
          paint();
          return;
        }
        state.open = null;
        state.stack = [];
        state.focus = null;
        state.module = null;
        state.node = null;
        paint();
        return;
      }
      var endBtn = e.target.closest('[data-end]');
      if (endBtn) {
        state.end = endBtn.getAttribute('data-end');
        state.module = null;
        state.node = null;
        state.open = null;
        state.stack = [];
        state.focus = null;
        paint();
        return;
      }
      var secBtn = e.target.closest('[data-section]');
      if (secBtn) {
        state.section = parseInt(secBtn.getAttribute('data-section'), 10);
        state.module = null;
        state.node = null;
        state.attn = null;
        state.open = null;
        state.stack = [];
        state.focus = null;
        state.end = null;
        paint();
        return;
      }
      var attnBtn = e.target.closest('[data-attn]');
      if (attnBtn) {
        state.attn = attnBtn.getAttribute('data-attn');
        state.module = null;
        state.node = null;
        paint();
      }
    });
  }

  window.paePageContext = function () {
    const resolved = current();
    if (!resolved?.graph) return { ready: false };
    const module = resolved.graph.modules[state.end || state.module];
    const node = state.node ? findNode(module, state.node) : null;
    return { ready: true, params: {
      model: resolved.family.label, model_id: state.modelId, version: state.versionId,
      section: sectionAt(resolved.graph)?.title,
      module: module?.name || state.module, operator: node?.name,
    } };
  };

  document.addEventListener('DOMContentLoaded', function () {
    fillSelects();
    bind();
    paint();
  });
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.type !== 'pae-theme') return;
    paint();
  });
})();
