#!/usr/bin/env node
'use strict';

var pass = 0, fail = 0;
function ok(cond, msg) {
  if (cond) pass++;
  else { fail++; console.error('  ✗ ' + msg); }
}

var groups = [];
var active = null;
var nextId = 1;

function response(data, status) {
  var encoded = JSON.stringify(data);
  return Promise.resolve({
    ok: (status || 200) < 400,
    status: status || 200,
    json: function () { return Promise.resolve(JSON.parse(encoded)); }
  });
}

globalThis.location = { origin: 'http://127.0.0.1:8790' };
globalThis.fetch = function (url, init) {
  var method = (init && init.method) || 'GET';
  var body = init && init.body
    ? (typeof init.body === 'string' ? JSON.parse(init.body) : init.body)
    : {};
  if (url === '/local-api/health') return response({ ok: true, groups_api: 1 });
  if (url === '/local-api/reference-roots') {
    return response({ ok: true, roots: [{ id: '1234567890abcdef', name: 'ProfilingData' }] });
  }
  if (/^\/local-api\/groups\/[^/]+\/upload\?/.test(url) && method === 'POST') {
    var uploadId = decodeURIComponent(/^\/local-api\/groups\/([^/]+)\/upload/.exec(url)[1]);
    var uploadGroup = groups.find(function (item) { return item.id === uploadId; });
    uploadGroup.members.scheduler.log = 'upload.log';
    return response({ ok: true, group: uploadGroup });
  }
  if (/^\/local-api\/groups\/[^/]+\/select-reference$/.test(url) && method === 'POST') {
    var pickedId = decodeURIComponent(/^\/local-api\/groups\/([^/]+)\/select-reference/.exec(url)[1]);
    var pickedGroup = groups.find(function (item) { return item.id === pickedId; });
    pickedGroup.members.profiling = 'ProfilingData';
    return response({
      ok: true,
      active: active,
      items: groups,
      records: groups,
      selected_root: { id: '1234567890abcdef', name: 'ProfilingData' }
    });
  }
  if (url === '/local-api/groups' && method === 'GET') {
    return response({
      ok: true, active: active, items: groups.map(function (g) { return { id: g.id, name: g.name }; }),
      records: groups
    });
  }
  if (url === '/local-api/groups' && method === 'POST') {
    var rec = {
      id: 'g' + nextId++, name: body.name, createdAt: Date.now(),
      members: body.members || { profiling: null, scheduler: {}, host: null, env: null, ibmc: null }
    };
    groups.push(rec);
    active = rec.id;
    return response({ ok: true, group: rec });
  }
  var match = /^\/local-api\/groups\/([^/]+)(?:\/(active|members|reference|mount\/[^/]+))?$/.exec(url);
  if (!match) return response({ ok: false, message: 'not found' }, 404);
  var id = decodeURIComponent(match[1]);
  var rec = groups.find(function (item) { return item.id === id; });
  if (!rec) return response({ ok: false, message: 'missing' }, 404);
  if (!match[2] && method === 'GET') {
    return response({ ok: true, active: active === id, group: rec });
  }
  if (match[2] === 'active' && method === 'POST') {
    active = id;
    return response({ ok: true, active: active, items: groups, records: groups });
  }
  if (match[2] === 'members' && method === 'PATCH') {
    return response({ ok: true, group: rec });
  }
  if (match[2] === 'reference' && method === 'POST') {
    rec.members.profiling = body.name;
    rec.reference = body;
    return response({ ok: true, active: active, items: groups, records: groups });
  }
  if (/^mount\//.test(match[2] || '') && method === 'DELETE') {
    var slot = match[2].slice('mount/'.length);
    if (slot === 'profiling') rec.members.profiling = null;
    if (rec.members.scheduler && Object.prototype.hasOwnProperty.call(rec.members.scheduler, slot)) {
      rec.members.scheduler[slot] = null;
    }
    return response({ ok: true, active: active, items: groups, records: groups });
  }
  if (!match[2] && method === 'PATCH') {
    if (body.name != null) rec.name = String(body.name).trim();
    if (body.active === true) active = id;
    return response({ ok: true, active: active === id, group: rec });
  }
  if (!match[2] && method === 'DELETE') {
    groups = groups.filter(function (item) { return item.id !== id; });
    if (active === id) active = groups.length ? groups[groups.length - 1].id : null;
    return response({ ok: true, active: active, items: groups, records: groups });
  }
  return response({ ok: false, message: 'method' }, 405);
};

var group = require('../../frontend/query/group.js');

group.create('组A')
  .then(function (rec) {
    ok(rec && rec.id === 'g1', 'create 使用桥 API');
    ok(group.activeId() === 'g1', 'active 来自桥状态');
    return group.rename('g1', '改名组');
  })
  .then(function (rec) {
    ok(rec.name === '改名组', 'rename 同步到桥');
    return group.uploadSource('log', { name: 'upload.log', type: 'text/plain' });
  })
  .then(function () {
    ok(group.snapshotMeta().members.log === 'upload.log', '上传成功后立即采用桥返回的真实挂载');
    return group.patchMembers('g1', {
      profiling: 'ds-a',
      scheduler: { log: 'service.log', plot: 'plot.html', stats: 'stats.log' },
      host: 'trace.ftrace'
    });
  })
  .then(function (rec) {
    ok(rec.members.profiling === null && rec.members.scheduler.log === 'upload.log' && rec.members.scheduler.plot === null, '兼容字段不能制造不存在的挂载');
    ok(group.snapshotMeta().members.plot === undefined, '未挂载文件不会出现在快照');
    return group.listReferenceRoots().then(function (roots) {
      ok(roots.length === 1 && roots[0].id === '1234567890abcdef', '读取授权引用根');
      return group.referenceSource('g1', 'profiling', roots[0].id, 'models/a', 'profiling');
    }).then(function () {
      ok(groups[0].reference && groups[0].reference.root_id === '1234567890abcdef', '引用信息写入桥');
      ok(groups[0].members.profiling === 'profiling', '引用成功后返回真实挂载');
      return group.removeSource('g1', 'profiling');
    }).then(function (rec) {
      ok(rec.members.profiling === null, '移除 Profiling 后桥侧状态同步清空');
      return group.selectReferenceDirectory('g1', 'profiling');
    }).then(function (selected) {
      ok(selected.root && selected.root.name === 'ProfilingData', '直接选择目录无需授权的根列表');
      ok(selected.rec.members.profiling === 'ProfilingData', '系统选择结果立即挂载到当前组');
    });
  })
  .then(function () {
    return group.create('组B');
  })
  .then(function (b) {
    return group.setActive('g1').then(function () {
      ok(group.activeId() === 'g1', 'setActive 写入桥');
      return group.remove('g1');
    });
  })
  .then(function () {
    ok(active === 'g2', '删除活跃组后由桥选择下一组');
    ok(groups.length === 1 && groups[0].id === 'g2', '删除组从桥列表消失');
  })
  .then(function () {
    console.log(fail ? ('FAIL ' + fail + '  pass ' + pass) : ('ok  ' + pass + ' pass'));
    process.exit(fail ? 1 : 0);
  })
  .catch(function (err) {
    console.error(err);
    process.exit(1);
  });
