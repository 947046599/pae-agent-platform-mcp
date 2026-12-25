/* app.js — UI 编排:模型家族→模型级联选择、表单构建/绑定、重算、错误条、chips、主题、壳 postMessage。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;
  const { dget } = KVC.util;
  const D = KVC.device;
  const C = KVC.catalog;
  const QUANT_OPTIONS = C ? C.QUANT_OPTIONS : ["bf16", "w8a8", "w4a8", "fp8", "fp4"];

  const state = {
    currentModel: null,   // KVC.MODELS.families[].models[] 条目
    result: null,
    error: null,
    profiling: null,      // Profiling 并行摘要(不含日志锚点)
    prefillSource: null,  // 最近一次预填来源: "servicelog" | "profiling" | null(仅提示用)
    currentVariant: null, // 权重仓库({ owner, repo, kind, quant, weightBytes, config })
    variantOptions: [],   // 当前模型的权重仓库候选(原始 + Eco-Tech 量化)
    quantInfo: null,      // 由仓库推导的 { quant, expertDtype }
    quantOverride: null,  // 外部预填(服务化日志/agent)显式指定的 { quant, expertDtype }
    repoConfig: null,     // ModelScope 仓库的 config.json(目录模型用它替代拍平 config)
    deviceBeforeA5: null, // 选 FP8/FP4 仓库时临时切 950DT,换回时恢复
    epAuto: true,         // EP 未被手动修改时,跟随「总卡数」= DP×TP
    dpAuto: true,         // DP 未被手动修改时,切设备后按「参考卡数×die ÷ TP」重算
    specCaps: { mtp: false, dspark: false }, // 当前权重里有没有 MTP / DSpark 张量
    promptTokens: null,   // 实际送进引擎的 prompt 长度(= 输入长度 + 模板增量)
    chatTemplateCalibrated: true, // 模板增量是否有实测依据(false=按 0 计并提示)
    kvMemOverride: null,  // 手动指定的 KV Cache Memory(GiB/卡);null=按预算链
    enableDsaCp: true,    // DSA CP 当前值(权重分片视图读；wq_b 复制/÷TP 取决于它)
    // 权重读取状态机：loading（读中，不计算）/ ready（已就绪，可计算）/ failed（读失败）
    // null = 尚未发起（首次执行前）。recompute 只在 ready 时才真正跑引擎。
    weightStatus: null,
    weightError: null,
  };

  // ---------- 表单字段定义 ----------
  const BASIC_FIELDS = [
    { key: "kv_cache_dtype", label: "KV 缓存精度", type: "select",
      options: [
        { value: "auto", label: "auto" },
        { value: "fp8", label: "fp8" },
        { value: "bf16", label: "bf16" },
      ],
      title: "auto:A5 用 fp8 压缩页表,A2/A3 用 bf16;显式 bf16 时 A5 切 A5_BF16 页表" },
    { key: "device_type", label: "芯片选择", type: "select", options: ["A2", "A3", "950PR", "950DT"] },
    { key: "npu_hbm_gb", label: "芯片显存 (GiB)", type: "number", min: 1, step: 1 },
    { key: "input_len", label: "输入长度 (tokens)", type: "number", min: 1, step: 1 },
    { key: "output_len", label: "输出长度 (tokens)", type: "number", min: 0, step: 1 },
    { key: "kv_cache_memory_gb", label: "KV Cache Memory(GiB)", type: "number", min: 0, step: 0.1,
      },
    { key: "aclgraph_count", label: "NPU graph 个数", type: "number", min: 0, step: 1 },
    { key: "cann_gb", label: "CANN + PTA + 算子 (GiB)", type: "number", min: 0, step: 0.1,
      title: "CANN + PTA + 算子预估(GiB)" },
    { key: "chat_mode", label: "请求方式", type: "select", options: [
      { value: "chat", label: "chat" },
      { value: "none", label: "非 chat" },
    ] },
    { key: "thinking_mode", label: "thinking（chat 时生效）", type: "select", options: [
      { value: "on", label: "开" },
      { value: "off", label: "关" },
    ] },
  ];
  const SERVING_FIELDS = [
    { key: "tp", label: "TP", type: "number", min: 1, step: 1 },
    { key: "ep", label: "EP", type: "number", min: 0, step: 1 },
    { key: "dp", label: "DP", type: "number", min: 1, step: 1 },
    { key: "max_model_len", label: "max_model_len", type: "number", step: 1 },
    { key: "max_num_batched_tokens", label: "max_num_batched_tokens", type: "number", step: 1 },
    { key: "gpu_memory_utilization", label: "gpu_memory_utilization", type: "number", min: 0.1, max: 0.99, step: 0.01 },
    { key: "block_size", label: "block_size", type: "number", step: 1 },
    { key: "spec_type", label: "spec 方式", type: "select", options: [
      { value: "none", label: "不开 spec" },
      { value: "mtp", label: "MTP" },
      { value: "dspark", label: "DSpark" },
    ] },
    { key: "num_speculative_tokens", label: "spec tokens", type: "number", min: 0, step: 1 },
    // DSA CP:开(默认)= wq_b 复制;关 = wq_b 走 ColumnParallel,按 TP 切分
    { key: "enable_dsa_cp", label: "DSA CP", type: "select", options: [
      { value: "on", label: "开" },
      { value: "off", label: "关" },
    ], title: "开=wq_b 复制(DSV4 默认);关=wq_b 按 TP 切分" },
  ];

  // 表单分组:模型配置 / 芯片设置 / 并行策略 / 服务参数 / 负载参数 / 运行时
  const byKey = (arr, keys) => keys.map((k) => arr.find((f) => f.key === k)).filter(Boolean);
  const MODEL_FIELDS = byKey(BASIC_FIELDS, []);
  const DEVICE_FIELDS = byKey(BASIC_FIELDS, ["device_type", "npu_hbm_gb"]);
  const LOAD_FIELDS = byKey(BASIC_FIELDS, ["input_len", "output_len", "chat_mode", "thinking_mode"]);
  const PARALLEL_FIELDS = byKey(SERVING_FIELDS, ["tp", "ep", "dp"]);
  // 运行时:KV Cache Memory 手动值 / NPU graph 张数 / CANN+PTA+算子预估
  const KVRT_FIELDS = byKey(BASIC_FIELDS, ["kv_cache_memory_gb", "aclgraph_count", "cann_gb"]);
  const KV_DTYPE_FIELD = byKey(BASIC_FIELDS, ["kv_cache_dtype"]);
  const RUNTIME_FIELDS = byKey(SERVING_FIELDS, ["max_model_len",
    "max_num_batched_tokens", "gpu_memory_utilization"])
    .concat(byKey(SERVING_FIELDS, ["block_size", "spec_type", "num_speculative_tokens"]))
    .concat(KV_DTYPE_FIELD)
    .concat(byKey(SERVING_FIELDS, ["enable_dsa_cp"]));

  // ---------- DOM helpers ----------
  function el(id) { return document.getElementById(id); }
  function fieldHtml(f) {
    // 输入框下的提示(optional / derived)已按需求去掉,只保留 label + 控件
    if (f.type === "check") {
      // 勾选行:框与文字内联、垂直居中;不设顶部 label,整行可点
      return `<div class="field check-field" id="fw-${f.key}">` +
        `<label class="check-row" for="f-${f.key}"><input type="checkbox" id="f-${f.key}">` +
        `<span>${F.escapeHtml(f.label)}</span></label></div>`;
    }
    let input;
    if (f.type === "select") {
      input = `<select id="f-${f.key}">` + f.options.map((o) => {
        const v = typeof o === "object" ? o.value : o;
        const l = typeof o === "object" ? o.label : o;
        return `<option value="${F.escapeAttr(v)}">${F.escapeHtml(l)}</option>`;
      }).join("") + `</select>`;
    } else if (f.type === "tri") {
      input = `<select id="f-${f.key}">` + f.triLabels.map((l, i) => `<option value="${i}">${F.escapeHtml(l)}</option>`).join("") + `</select>`;
    } else {
      input = `<input type="${f.type === "number" ? "number" : "text"}" id="f-${f.key}"` +
        (f.placeholder ? ` placeholder="${F.escapeAttr(f.placeholder)}"` : "") +
        (f.title ? ` title="${F.escapeAttr(f.title)}"` : "") +
        (f.min !== undefined ? ` min="${f.min}"` : "") +
        (f.max !== undefined ? ` max="${f.max}"` : "") +
        (f.step !== undefined ? ` step="${f.step}"` : "") + `>`;
    }
    return `<div class="field" id="fw-${f.key}"><label for="f-${f.key}">${F.escapeHtml(f.label)}</label>${input}</div>`;
  }

  function buildForm() {
    el("form-model").innerHTML = MODEL_FIELDS.map(fieldHtml).join("");
    el("form-device").innerHTML = DEVICE_FIELDS.map(fieldHtml).join("");
    el("form-load").innerHTML = LOAD_FIELDS.map(fieldHtml).join("");
    el("form-kvrt").innerHTML = KVRT_FIELDS.map(fieldHtml).join("");
    el("form-parallel").innerHTML = PARALLEL_FIELDS.map(fieldHtml).join("");
    el("form-runtime").innerHTML = RUNTIME_FIELDS.map(fieldHtml).join("");
    const handler = () => scheduleRecompute();
    // 芯片选择变化时,芯片显存跟随该芯片的标称值(可再手改)
    const devNode = el("f-device_type");
    if (devNode) devNode.addEventListener("change", syncChipHbm);
    const epNode = el("f-ep");
    if (epNode) {
      const markManual = () => { state.epAuto = false; };
      epNode.addEventListener("input", markManual);
      epNode.addEventListener("change", markManual);
    }
    // 手动填过 DP → 不再随设备/模型自动重算(与 EP 同构:只提示不自纠)
    const dpNode = el("f-dp");
    if (dpNode) {
      const markManual = () => { state.dpAuto = false; };
      dpNode.addEventListener("input", markManual);
      dpNode.addEventListener("change", markManual);
    }
    const specTypeNode = el("f-spec_type");
    if (specTypeNode) specTypeNode.addEventListener("change", ensureSpecTokens);
    for (const f of [...BASIC_FIELDS, ...SERVING_FIELDS]) {
      const node = el("f-" + f.key);
      node.addEventListener("change", handler);
      if (f.type === "text" || f.type === "number") node.addEventListener("input", handler);
    }
    // 并行字段(TP/DP/EP)在手动填写时保持独立;未手填前按自动派生规则随模型/设备刷新
  }

  // ---------- 模型家族 → 模型 级联 ----------
  let FAMILIES = [];
  function buildModelSelects() {
    FAMILIES = C.visibleFamilies();
    const fams = FAMILIES;
    el("family-select").innerHTML = fams.map((f) =>
      `<option value="${F.escapeAttr(f.name)}">${F.escapeHtml(f.name)}</option>`).join("");
    el("family-select").addEventListener("change", onFamilyChange);
    el("model-select").addEventListener("change", onModelChange);
    el("weight-select").addEventListener("change", onVariantChange);
    if (fams.length) {
      // 默认优先 DeepSeek-V4-Flash-0731(目录顺序里在 DeepSeek 末尾),否则第一个模型
      const prefer = [state.initialModel, "DeepSeek-V4-Flash-0731", "DeepSeek-V4-Flash", "DeepSeek-V4-Pro"].filter(Boolean);
      let pickFam = fams[0], pickModel = null;
      for (const want of prefer) {
        for (const f of fams) {
          const m = f.models.find((x) => x.name === want);
          if (m) { pickFam = f; pickModel = m; break; }
        }
        if (pickModel) break;
      }
      el("family-select").value = pickFam.name;
      fillModelOptions(pickFam);
      if (pickModel) {
        el("model-select").value = pickModel.name;
        onModelChange();
      }
    }
  }

  function variantKey(v) { return C.variantKey(v); }

  /** 若所选量化仅 950PR/950DT 支持则自动切 950DT;换回非 FP 仓库时恢复原设备。 */
  function syncDeviceForQuant(quant, allowSwitch) {
    if (!allowSwitch || !quant) return false;
    const needA5 = quant === "fp8" || quant === "fp4";
    const devEl = el("f-device_type");
    if (!devEl) return false;
    const isA5 = D.normalizeDeviceFamily(devEl.value) === "A5";
    let deviceChanged = false;
    if (needA5 && !isA5) {
      state.deviceBeforeA5 = devEl.value;
      devEl.value = "950DT";
      deviceChanged = true;
    } else if (!needA5 && isA5 && state.deviceBeforeA5) {
      devEl.value = state.deviceBeforeA5;
      state.deviceBeforeA5 = null;
      deviceChanged = true;
    }
    if (deviceChanged) syncChipHbm();
    return deviceChanged;
  }

  /** 仓库变化 → 解析 quantization / expert_dtype(config.json 优先,失败用仓库名)。 */
  function applyVariantInfo(v, autoDevice) {
    if (!v) { state.quantInfo = null; state.repoConfig = null; return; }
    state.repoConfig = null;
    state.quantInfo = {
      owner: v.owner, repo: v.repo,
      quant: KVC.repo ? KVC.repo.normalizeQuant(v.quant) : (v.quant || null),
      expertDtype: v.expertDtype || null,
    };
    if (!KVC.repo) return;
    const key = variantKey(v);
    KVC.repo.describe(v.owner, v.repo, v.quant).then((info) => {
      const cur = state.currentVariant;
      if (!cur || key !== variantKey(cur)) return;
      let changed = false;
      if (info.caps) applySpecCaps(info.caps, false);
      if (info.config) {
        const hadNone = !state.repoConfig;
        state.repoConfig = info.config;
        if (hadNone) changed = true;
      }
      if (!state.quantOverride) {
        const prev = state.quantInfo || {};
        if (prev.quant !== info.quant || (prev.expertDtype || null) !== (info.expertDtype || null)) {
          changed = true;
        }
        state.quantInfo = Object.assign({}, prev, {
          quant: info.quant, expertDtype: info.expertDtype,
        });
        if (syncDeviceForQuant(info.quant, autoDevice)) changed = true;
      }
      if (changed) scheduleRecompute();
    }).catch(() => {});
  }

  /** 权重下拉:原始权重 + Eco-Tech 量化权重(默认取第一个量化仓库)。 */
  function fillVariantOptions(m, autoDevice) {
    const sel = el("weight-select");
    state.variantOptions = C.variantOptions(m);
    const vs = state.variantOptions;
    if (!vs.length) {
      sel.innerHTML = `<option value="">跟随模型</option>`;
      sel.disabled = true;
      state.currentVariant = null;
      applyVariantInfo(null);
      return;
    }
    sel.disabled = false;
    sel.innerHTML = vs.map((v) =>
      `<option value="${F.escapeAttr(variantKey(v))}">${F.escapeHtml(variantKey(v))}</option>`).join("");
    const pick = C.pickDefaultVariant(m, vs);
    sel.value = variantKey(pick);
    state.currentVariant = pick;
    applyVariantInfo(pick, autoDevice);
  }

  function onVariantChange() {
    const m = state.currentModel;
    if (!m) return;
    const key = el("weight-select").value;
    const v = (state.variantOptions || []).find((x) => variantKey(x) === key) || null;
    state.currentVariant = v;
    state.quantOverride = null;   // 手动换仓库即放弃外部预填的量化覆盖
    state.checkpointWeightBytes = null;   // 换仓库 → 旧的实读权重不再适用
    state.weightStatus = null;            // 回到「未发起」，由 recompute 触发读取
    state.weightError = null;
    applyVariantInfo(v, true);
    scheduleRecompute();
  }

  function fillModelOptions(fam) {
    el("model-select").innerHTML = fam.models.map((m) =>
      `<option value="${F.escapeAttr(m.name)}">${F.escapeHtml(m.name)}</option>`).join("");
    if (fam.models.length) el("model-select").value = fam.models[0].name;
  }

  function currentFamily() {
    const name = el("family-select").value;
    const fams = FAMILIES.length ? FAMILIES : C.visibleFamilies();
    return fams.find((f) => f.name === name) || null;
  }

  function onFamilyChange() {
    const fam = currentFamily();
    if (fam) fillModelOptions(fam);
    onModelChange();
  }

  function onModelChange() {
    state.calculatorMaxSeqs = null;
    const fam = currentFamily();
    const name = el("model-select").value;
    state.currentModel = (fam && fam.models.find((m) => m.name === name)) || null;
    state.prefillMiss = null;   // 手动选择即解决未命中
    state.quantOverride = null; // 换模型 = 量化重新跟仓库走
    state.deviceBeforeA5 = null;
    state.checkpointWeightBytes = null;   // 换模型 → 旧的实读权重不再适用
    state.weightStatus = null;            // 回到「未发起」，由 recompute 触发读取
    state.weightError = null;
    fillVariantOptions(state.currentModel, true);
    fillFormFromModel();
    syncDeviceForQuant(state.quantInfo && state.quantInfo.quant, true);
    scheduleRecompute();
  }

  // ---------- 表单 ↔ input ----------
  // 存储的设备串(a2/a5/…)规范化为下拉显示值(A2/A3/950PR/950DT)
  /** 设备值 → 下拉框显示名。deviceHbmKey 已直接返回显示名,这里只做兜底（默认 950DT）。 */
  function deviceDisplay(v) {
    return KVC.device.deviceHbmKey(v || "950DT") || "950DT";
  }

  /** 所选芯片的标称 HBM(GiB),用于「芯片显存」默认值。 */
  function chipHbmGb(deviceDisplayValue) {
    const key = KVC.device.deviceHbmKey(deviceDisplayValue);
    const table = (KVC.common && KVC.common.DEVICE_HBM_GB) || {};
    const v = key && Object.prototype.hasOwnProperty.call(table, key) ? table[key] : null;
    return (v !== null && Number.isFinite(Number(v))) ? Number(v) : null;
  }

  /** 芯片选择变化/模型切换时,把「芯片显存」重置为该芯片的标称显存。 */
  /** 芯片选择变化时,芯片显存跟随该芯片的标称值(可再手改);
   *  A3 每卡 2 die,DP 若仍是自动值则按「参考卡数×die ÷ TP」重算,
   *  否则 world 会与卡数对不上(DP=1 + 1 卡 A3 → world=2)。 */
  function syncChipHbm() {
    const node = el("f-npu_hbm_gb");
    if (node) {
      const v = chipHbmGb(el("f-device_type").value);
      if (v !== null) node.value = String(v);
    }
    if (state.dpAuto) syncDpFromRefCards();
  }

  /** DP = 参考卡数 × 每卡 die 数 ÷ TP(仅当 DP 未被手动修改)。 */
  function syncDpFromRefCards() {
    const m = state.currentModel;
    const d = (m && m.defaults) || {};
    const cards = Math.trunc(Number(d.num_npus) || 0);
    if (cards <= 0) return;
    const dies = KVC.device.diesPerCard(
      KVC.device.normalizeDeviceFamily(el("f-device_type").value)) || 1;
    const tpNow = Math.trunc(Number(numFromForm("tp")) || 1);
    const dp = (cards * dies) / tpNow;
    if (dp >= 1 && Number.isInteger(dp)) el("f-dp").value = String(dp);
  }

  /** 当前模型 config(含实读 repoConfig 与嵌套展开)。 */
  function modelInnerConfig(m) {
    return C ? C.activeInnerConfig(m, state) : KVC.util.innerConfig((m && m.model_config) || {});
  }

  /** 模型条目自带的 MTP / DSpark 能力(参考部署的 spec 方式也算)。 */
  function capsFromModel(m) {
    return C ? C.capsFromModel(m, state) : { mtp: false, dspark: false };
  }

  /** 合并能力并重建「spec 方式」选项:没有 MTP/DSpark 权重时只能选不开 spec。 */
  function applySpecCaps(caps, replace) {
    const cur = state.specCaps || { mtp: false, dspark: false };
    state.specCaps = replace
      ? { mtp: Boolean(caps && caps.mtp), dspark: Boolean(caps && caps.dspark) }
      : { mtp: Boolean(cur.mtp || (caps && caps.mtp)),
          dspark: Boolean(cur.dspark || (caps && caps.dspark)) };
    rebuildSpecOptions();
  }

  function rebuildSpecOptions() {
    const sel = el("f-spec_type");
    if (!sel) return;
    const prev = sel.value;
    const opts = [{ value: "none", label: "不开 spec" }];
    // 只保留 MTP(DSpark 选项已下线);有 draft 权重就能选 MTP
    if (state.specCaps.mtp || state.specCaps.dspark) opts.push({ value: "mtp", label: "MTP" });
    sel.innerHTML = opts.map((o) =>
      `<option value="${F.escapeAttr(o.value)}">${F.escapeHtml(o.label)}</option>`).join("");
    sel.value = opts.some((o) => o.value === prev) ? prev : "none";
    updateSpecAvailability();
    if (sel.value !== prev) scheduleRecompute();
  }

  /** checkpoint 表读完后回填能力(权重里真实存在 MTP/DSpark 张量)。 */
  function onWeightCaps(caps) {
    if (!caps) return;
    if (!caps.mtp && !caps.dspark) return;
    applySpecCaps(caps, false);
  }

  function fillFormFromModel() {
    const m = state.currentModel;
    if (!m) return;
    const d = m.defaults || {};
    const serving = d.serving || {};
    // 量化格式 / 专家量化跟着权重仓库走(见 applyVariantInfo),不再有输入框
    el("f-kv_cache_dtype").value = "auto";
    el("f-device_type").value = deviceDisplay(d.device_type);
    syncChipHbm();   // 芯片显存默认跟随该芯片
    el("f-input_len").value = d.input_len !== undefined && d.input_len !== null ? d.input_len : "";
    el("f-output_len").value = d.output_len !== undefined && d.output_len !== null ? d.output_len : "";
    // chat 模板默认按 chat + thinking（DSV4 服务端 /v1/chat/completions 的默认行为）
    el("f-chat_mode").value = "chat";
    el("f-thinking_mode").value = "on";
    updateThinkingAvailability();
    for (const f of SERVING_FIELDS) {
      const node = el("f-" + f.key);
      if (f.type === "tri") { node.value = "0"; continue; }
      if (f.type === "check") {
        node.checked = Boolean(d[f.key]);
        continue;
      }
      const v = serving[f.key];
      node.value = (v !== undefined && v !== null) ? v : "";
    }
    // 两个字段不取模型参考部署值：
    //   · gpu_memory_utilization 默认固定 0.9
    //   · max_model_len 默认取 config.json 的 max_position_embeddings
    el("f-gpu_memory_utilization").value = "0.9";
    // NPU graph 张数 / CANN+PTA+算子预估:默认 5 张 / 1 GiB
    el("f-aclgraph_count").value = "5";
    el("f-cann_gb").value = "1";
    // DSA CP 默认开(vLLM DSV4 默认);模型条目可覆盖
    el("f-enable_dsa_cp").value = d.enable_dsa_cp === false ? "off" : "on";
    {
      const maxPos = modelMaxPositionEmbeddings(m.model_config);
      el("f-max_model_len").value = maxPos !== null ? maxPos : "";
    }
    // spec 方式：先按模型/权重能力建选项(没有 MTP/DSpark 权重就只能「不开 spec」),
    // 官方 0731/0813 默认 DSpark；有 MTP 层且 spec tokens>0 默认 MTP；否则不开
    // （必须放在 SERVING_FIELDS 回填之后，否则 spec_type 会被清空）
    applySpecCaps(capsFromModel(m), true);
    {
      const want = (m.spec_method === "dspark" ? "mtp" : m.spec_method)
        || ((Number(serving.num_speculative_tokens) || 0) > 0 ? "mtp" : "none");
      const optList = el("f-spec_type").options;
      const has = optList ? Array.from(optList).some((o) => o.value === want) : true;
      el("f-spec_type").value = has ? want : "none";
    }
    updateSpecAvailability();
    // 并行字段:TP 取模型参考默认;DP 缺失时由参考卡数反推
    // (NPU 卡数不再输入,world = DP×TP,卡数 = world ÷ 每卡 die 数)
    state.dpAuto = true;   // 换模型 = DP 回到自动口径
    if (serving.dp === undefined || serving.dp === null) {
      syncDpFromRefCards();
    }
    // EP 默认 = 总卡数,且未手改时随 TP/DP 变化自动跟随
    state.epAuto = true;
    {
      const cards = Math.trunc(Number(d.num_npus) || 0);
      const tpNow = Math.trunc(Number(serving.tp) || 1);
      const dpRaw = Math.trunc(Number(serving.dp) || 0);
      const dpNow = dpRaw > 0 ? dpRaw
        : (cards > 0 ? Math.max(1, Math.trunc(cards * D.diesPerCard(D.normalizeDeviceFamily(el("f-device_type").value)) / tpNow)) : 1);
      const epDef = dpNow * tpNow;
      if (!el("f-ep").value) el("f-ep").value = String(Math.max(1, epDef));
    }
    // KV Cache Memory 默认留空 = 按预算链推导
    el("f-kv_cache_memory_gb").value = "";
  }

  /** config.json 的 max_position_embeddings（支持 text_config 等嵌套）；取不到返回 null。 */
  function modelMaxPositionEmbeddings(cfg) {
    if (!cfg) return null;
    let inner = KVC.profile.unwrapModelConfig ? KVC.profile.unwrapModelConfig(cfg) : cfg;
    for (const nest of ["text_config", "llm_config", "language_config"]) {
      if (inner && typeof inner[nest] === "object" && inner[nest] !== null) { inner = inner[nest]; break; }
    }
    const v = Number(inner && inner.max_position_embeddings);
    return Number.isFinite(v) && v > 0 ? Math.trunc(v) : null;
  }

  function numFromForm(key) {
    const node = el("f-" + key);
    if (!node) return null;
    const raw = node.value;
    if (raw === "" || raw === null) return null;
    const v = Number(raw);
    return Number.isFinite(v) ? v : null;
  }

  function buildEffInput() {
    const m = state.currentModel;
    const base = (m && m.defaults) || {};
    const baseServing = base.serving || {};
    const serving = Object.assign({}, baseServing);
    // 数值字段:非空覆盖,空=删键(走引擎回退链);dp 空时引擎按 world÷TP 推导
    for (const k of ["max_model_len", "max_num_batched_tokens", "gpu_memory_utilization", "block_size", "dp"]) {
      const v = numFromForm(k);
      if (v !== null) serving[k] = v;
      else delete serving[k];
    }
    // 表单不再提供 PP / max_num_seqs / async_scheduling:清掉模型默认/导入数据里可能残留的键
    delete serving.pipeline_parallel_size;
    delete serving.pp_layer_partition;
    delete serving.max_num_seqs;
    if (state.calculatorMaxSeqs > 0) serving.max_num_seqs = state.calculatorMaxSeqs;
    delete serving.async_scheduling;
    const tp = numFromForm("tp");
    if (tp !== null) serving.tp = Math.trunc(tp);
    // chat 模板:请求方式(chat / 非 chat)+ thinking 开关 → 模板 token 增量。
    // 增量按模型族(data):查表(common.js CHAT_TEMPLATE_TOKENS);未校准的族返回 null,
    // 按 0 计并在 KPI 提示「模板增量未校准」。原始值与增量记在 state 里给展示。
    const rawInput = numFromForm("input_len");
    const chatMode = el("f-chat_mode").value;             // chat | none
    const thinkingOn = el("f-thinking_mode").value === "on";
    const templateMode = chatMode === "chat"
      ? (thinkingOn ? "chat-thinking" : "chat-no-thinking")
      : "none";
    const innerForChat = modelInnerConfig(state.currentModel);
    const curModelType = (innerForChat && innerForChat.model_type)
      || (state.currentModel && state.currentModel.model_config && state.currentModel.model_config.model_type)
      || "";
    const templateTokensRaw = KVC.evaluate.chatTemplateTokens(templateMode, curModelType);
    const templateTokens = templateTokensRaw === null ? 0 : templateTokensRaw;
    state.chatTemplateCalibrated = templateTokensRaw !== null;
    state.chatTemplateTokens = templateTokens;
    state.promptTokens = rawInput === null ? null : rawInput + templateTokens;
    state.kvMemOverride = numFromForm("kv_cache_memory_gb");
    const specType = el("f-spec_type").value;            // none | mtp | dspark
    const spec = numFromForm("num_speculative_tokens");
    serving.num_speculative_tokens = specType === "none"
      ? 0 : (spec !== null ? Math.trunc(spec) : 0);
    // EP 独立输入:空=TP×DP(不发 ep 键,走引擎缺省口径,专家跨 TP×DP 组并行);
    // 0=无专家并行(专家按 TP 切分,权重口径同为 routed÷TP,发 ep=TP);
    // 显式值原样(引擎校验整除 DP×TP)
    const epVal = numFromForm("ep");
    serving.enable_expert_parallel = true;
    if (epVal === 0) {
      // EP=0 = 不开专家并行:专家按 TP 切分(routed÷TP,发 ep=TP,enable_expert_parallel=false)
      serving.enable_expert_parallel = false;
      serving.ep = Math.max(1, Math.trunc(serving.tp || 1));
    } else if (epVal !== null && epVal > 0) {
      serving.ep = Math.trunc(epVal);
    }
    // prefix caching 固定开启(表单不再提供开关)
    const enablePrefix = true;

    // 量化格式/专家量化:外部显式覆盖 > 所选权重仓库(config.json 优先,仓库名兜底) > 模型条目默认
    const qi = state.quantInfo || null;
    const quantFromRepo = qi && QUANT_OPTIONS.includes(qi.quant) ? qi.quant : null;
    const quantization = (state.quantOverride && state.quantOverride.quant)
      || quantFromRepo
      || (QUANT_OPTIONS.includes(m && m.quantization_default) ? m.quantization_default : "bf16");
    // 选了仓库就以仓库为准(expert_dtype 允许为空 = 跟随量化格式);
    // 没有仓库(自定义 config)才用模型条目里的默认值
    const expertDtype = (state.quantOverride && state.quantOverride.expertDtype)
      || (state.currentVariant
        ? ((qi && qi.expertDtype) || null)
        : ((baseServing && baseServing.expert_dtype) || base.expert_dtype || null));
    // NPU 卡数 = DP×TP ÷ 每卡 die 数(卡数不再手填)
    const diesPerCard = KVC.device.diesPerCard(
      KVC.device.normalizeDeviceFamily(el("f-device_type").value)) || 1;
    const world = Math.trunc(serving.dp || 1) * Math.trunc(serving.tp || 1);
    // 激活 / 非 torch 用单一结构公式;这里也把图捕获数量和 CANN 传入 engineDefaults
    const inner = modelInnerConfig(m);
    const nExpForm = inner.n_routed_experts || inner.num_experts || inner.num_local_experts
      || inner.moe_num_experts || 0;
    const topkForm = inner.num_experts_per_tok || inner.moe_topk
      || inner.num_experts_per_token || inner.moe_top_k || 0;
    const isMoeForm = KVC.util.isMoeConfig(inner);
    const graphCountForm = numFromForm("aclgraph_count");
    const cannGbForm = numFromForm("cann_gb");
    const activeRawCfg = C ? C.activeModelConfig(m, state) : ((m && m.model_config) || null);
    const extraActDims = (KVC.memModel && KVC.memModel.extractActivationDims)
      ? KVC.memModel.extractActivationDims(activeRawCfg || inner, null) : {};
    const memC = KVC.memModel ? KVC.memModel.compute({
      hidden: inner.hidden_size,
      topk: topkForm,
      nExp: nExpForm,
      dp: serving.dp || 1, tp: serving.tp || 1,
      ep: isMoeForm ? (serving.ep || (serving.dp || 1) * (serving.tp || 1)) : 1,
      isMoe: isMoeForm,
      enableEp: isMoeForm && serving.enable_expert_parallel !== false,
      deviceType: el("f-device_type").value,
      mnbts: serving.max_num_batched_tokens || 8192,
      maxBS: serving.max_num_seqs || 64,
      graphCount: graphCountForm,
      cannGB: cannGbForm,
      intermediateSize: extraActDims.intermediateSize || 0,
      visionHidden: extraActDims.visionHidden || 0,
      visionInter: extraActDims.visionInter || 0,
      visionHeads: extraActDims.visionHeads || 0,
      visionTokens: extraActDims.visionTokens || 0,
    }) : null;
    state.memComponents = memC;
    const engineDefaults = Object.assign({}, (m && m.defaults && m.defaults.engine_defaults) || {});
    if (memC) {
      engineDefaults.npu_graph_gb = memC.aclgraph;
      engineDefaults.npu_graph_count = graphCountForm !== null ? graphCountForm : 5;
      engineDefaults.cann_gb = cannGbForm !== null ? cannGbForm : 1.0;
      engineDefaults.os_reserved_gb = memC.os;
    }
    return {
      model: (m && (m.compute_name || m.name)) || "",
      quantization: quantization,
      device_type: el("f-device_type").value,
      npu_hbm_override_gb: numFromForm("npu_hbm_gb"),
      num_npus: Math.ceil(world / diesPerCard),
      input_len: state.promptTokens,
      output_len: numFromForm("output_len"),
      kv_cache_memory_gb: numFromForm("kv_cache_memory_gb"),
      kv_cache_dtype: el("f-kv_cache_dtype").value === "auto"
        ? null : el("f-kv_cache_dtype").value,
      expert_dtype: expertDtype,
      spec_method: specType === "none" ? null
        : (((m && m.spec_method === "dspark")
            || (state.currentVariant && /dspark/i.test(String(state.currentVariant.repo || "")))
            || state.specCaps.dspark)
          ? "dspark" : specType),
      enable_dsa_cp: elsDsaCp(),
      defaults: Object.keys(engineDefaults).length ? engineDefaults : null,
      serving: serving,
      enable_prefix_caching: enablePrefix,
      enable_sparse_sfa_c8: D.normalizeDeviceFamily(el("f-device_type").value) !== "A5"
        && Boolean(base.enable_sparse_sfa_c8),
      enable_sparse_li_c8: D.normalizeDeviceFamily(el("f-device_type").value) !== "A5"
        && Boolean(base.enable_sparse_li_c8),
      model_config: C ? C.activeModelConfig(m, state) : ((m && m.model_config) || null),
      // 目录权重仓库的实测总量(GiB,全模型):引擎按自身分片比例缩放每卡权重
      weight_full_gb: (state.currentVariant && state.currentVariant.weightBytes)
        ? state.currentVariant.weightBytes / 1073741824 : null,
      // checkpoint 实读的每卡权重(GiB):权重清单加载完成后回填,引擎用它替代结构推导,
      // 保证「KV Cache Memory 预估」与「显存构成」的 weight_per_npu 是同一个数
      checkpoint_weight_gb_per_npu: (state.checkpointWeightBytes > 0)
        ? state.checkpointWeightBytes / 1073741824 : null,
      // peak activation / non-torch 结构估算的模型三维(显存构成用同一组入参)
      mem_model_dims: inner ? {
        hidden: Math.trunc(inner.hidden_size || 0),
        topk: Math.trunc(inner.num_experts_per_tok || inner.moe_topk
          || inner.num_experts_per_token || inner.moe_top_k || 0),
        nExp: Math.trunc(inner.n_routed_experts || inner.num_experts
          || inner.num_local_experts || inner.moe_num_experts || 0),
        maxBS: Math.trunc(serving.max_num_seqs || 0),
        intermediateSize: extraActDims.intermediateSize || 0,
        isVL: Boolean(extraActDims.isVL),
        visionHidden: extraActDims.visionHidden || 0,
        visionInter: extraActDims.visionInter || 0,
        visionHeads: extraActDims.visionHeads || 0,
        visionTokens: extraActDims.visionTokens || 0,
      } : null,
    };
  }

  // ---------- 权重清单加载状态(进度条 / ACTIVE MODEL / 隐藏结果) ----------
  function setResultsLoading(on) {
    const box = (typeof document.querySelector === "function")
      ? document.querySelector(".results") : null;
    if (box) box.classList.toggle("is-loading", Boolean(on));
  }

  function renderWeightProgress() {
    const box = el("weight-progress");
    const lbl = el("weight-progress-label");
    const bar = el("weight-progress-bar");
    if (!box) return;
    const w = state.weightLoading;
    if (!w) { box.hidden = true; return; }
    box.hidden = false;
    const track = box.querySelector(".wp-bar");
    const indeterminate = !(w.total > 0);
    if (track) track.classList.toggle("indeterminate", indeterminate);
    if (bar) {
      bar.style.width = indeterminate ? "" : Math.min(100, w.done / w.total * 100) + "%";
    }
    if (lbl) {
      lbl.textContent = w.total > 0
        ? `读取权重清单 ${w.done} / ${w.total}`
        : "读取权重清单…";
    }
  }

  function renderActiveModel() {
    const box = el("active-model");
    if (!box) return;
    const v = state.activeRepo;
    if (!v || state.weightLoading) { box.hidden = true; box.innerHTML = ""; return; }
    const label = `${v.owner}/${v.repo}`;
    box.hidden = false;
    box.innerHTML = `ACTIVE MODEL <a href="https://modelscope.cn/models/${F.escapeAttr(v.owner)}/${F.escapeAttr(v.repo)}" target="_blank" rel="noopener">${F.escapeHtml(label)}</a>`;
    renderModelMeta();
  }

  /** ACTIVE MODEL 下的模型结构信息(参考 infer-memory-visualizer)。 */
  function renderModelMeta() {
    const box = el("active-model-meta");
    if (!box) return;
    const kv = state.result;
    if (!state.activeRepo || state.weightLoading || state.zeroMode || !kv) {
      box.hidden = true; box.innerHTML = ""; return;
    }
    const cfg = modelInnerConfig(state.currentModel || {});
    const c = kv.combinations[0] || {};
    const experts = Number(cfg.n_routed_experts || cfg.num_experts || cfg.num_local_experts || cfg.moe_num_experts || 0);
    const topk = Number(cfg.num_experts_per_tok || cfg.moe_topk || cfg.num_experts_per_token || cfg.moe_top_k || 0);
    const isMoe = KVC.util.isMoeConfig(cfg);
    const epForm = Number(numFromForm("ep"));
    const epNo = epForm === 0;                       // EP=0:不开专家并行
    const ep = !isMoe ? 0 : (epNo ? 0 : Math.max(1, Math.trunc(c.ep || 1)));
    const tpMeta = Math.max(1, Math.trunc(c.tp || 1));
    const localExperts = experts ? Math.round(experts / (epNo ? tpMeta : ep)) : 0;
    const items = [
      ["Hidden size", cfg.hidden_size != null ? Number(cfg.hidden_size).toLocaleString("en-US") : "—"],
      ["层数", cfg.num_hidden_layers != null ? String(cfg.num_hidden_layers) : "—"],
      ["专家总数", experts ? String(experts) : "—"],
      ["MoE", isMoe ? "是" : "否"],
      ["TopK 专家", topk ? String(topk) : "—"],
      ["EP size", isMoe ? String(epNo ? 0 : ep) : "—"],
      ["本地专家数", experts ? String(localExperts) + (epNo && tpMeta > 1 ? ` (÷TP${tpMeta})` : "") : "—"],
    ];
    if (state.chatTemplateCalibrated === false) {
      items.push(["模板增量", "未校准 (+0)"]);
    }
    box.hidden = false;
    // 标题在上、数字在下,8 列铺满整行
    box.innerHTML = items.map((it) =>
      `<div class="mi"><span>${F.escapeHtml(it[0])}</span><b>${F.escapeHtml(it[1])}</b></div>`).join("");
  }

  function beginWeightLoad(owner, repo) {
    state.activeRepo = owner && repo ? { owner: owner, repo: repo } : null;
    state.weightStatus = "loading";
    state.weightError = null;
    state.weightLoading = { done: 0, total: 0 };
    setResultsLoading(true);
    renderWeightProgress();
    renderActiveModel();
    // loading 期间以 0 占位刷新所有视图，避免残留上一个模型的旧数值
    renderResultViews(state.result || buildWeightLoadInput());
  }

  function weightLoadProgress(done, total) {
    if (!state.weightLoading) state.weightLoading = { done: 0, total: 0 };
    state.weightLoading.done = done;
    state.weightLoading.total = total;
    renderWeightProgress();
  }

  /** 加载结束(成功带 full/per 字节;失败 error=true):恢复结果区并同步显存构成。 */
  function endWeightLoad(res) {
    state.weightLoading = null;
    if (res && res.owner && res.repo) {
      state.activeRepo = { owner: res.owner, repo: res.repo };
    }
    let changed = false;
    const okBytes = (res && Number(res.perBytes) > 0) ? Number(res.perBytes) : 0;
    if (okBytes > 0) {
      const prev = (state.checkpointWeightBytes === null
        || state.checkpointWeightBytes === undefined) ? null : Number(state.checkpointWeightBytes);
      state.checkpointWeightBytes = okBytes;
      changed = (prev === null || Math.abs(okBytes - prev) > 1);
      state.weightStatus = "ready";
      state.weightError = null;
    } else if (res && res.error) {
      state.weightStatus = "failed";
      state.weightError = String(res.reason || "权重清单读取失败");
    }
    setResultsLoading(false);
    renderWeightProgress();
    renderActiveModel();
    if (state.weightStatus === "ready") {
      if (changed || state.result === null) recompute();
      else renderResultViews(state.result);
    } else {
      renderWeightNotReady();
    }
  }

  /** 权重未就绪（loading / failed）时的结果区渲染：不计算，只显示状态。 */
  function renderWeightNotReady() {
    const err = state.weightError;
    if (state.weightStatus === "failed") {
      el("error-bar").hidden = false;
      el("error-bar").textContent = "无法读取权重：" + (err || "未知原因");
      KVC.kpi.renderError();
      const hero = el("hero-memory");
      if (hero) hero.innerHTML = "";
      for (const v of ["kv-memory", "host-memory", "concurrency"]) {
        const node = el(v);
        if (node) node.innerHTML = "";
      }
      const host = el("weight-split");
      if (host) {
        host.innerHTML = `<div class="weight-block-error">`
          + `<div class="wb-error-title">无法读取权重</div>`
          + `<div class="wb-error-body">${F.escapeHtml(err || "未知原因")}</div>`
          + `<div class="wb-error-hint">每卡权重只来自 checkpoint 实读（ModelScope safetensors header 求和）。`
          + `请检查网络与该模型的权重仓库是否可访问。</div></div>`;
      }
    } else {
      el("error-bar").hidden = true;
      renderResultViews(state.result || buildWeightLoadInput());
    }
  }

  // ---------- 重算 ----------
  let rafPending = false;
  function scheduleRecompute() {
    if (rafPending) return;
    rafPending = true;
    requestAnimationFrame(() => { rafPending = false; recompute(); });
  }

  /** 选了 MTP / DSpark 但 spec tokens 还是 0/空时,补一个默认值,
   *  否则引擎与权重分片都不会计入 draft 权重(看起来像"没变化")。 */
  function ensureSpecTokens() {
    const mode = el("f-spec_type").value;
    const node = el("f-num_speculative_tokens");
    if (!mode || mode === "none" || !node) return;
    const v = Number(node.value);
    if (v > 0) return;
    const m = state.currentModel;
    const ref = Number(m && m.defaults && m.defaults.serving
      && m.defaults.serving.num_speculative_tokens) || 0;
    node.value = String(ref > 0 ? Math.trunc(ref) : (mode === "dspark" ? 3 : 1));
  }

  /** EP 未被手动修改时:EP = 总卡数 = DP×TP。 */
  function syncEpAuto() {
    if (!state.epAuto) return;
    const node = el("f-ep");
    if (!node) return;
    const tp = Math.trunc(Number(numFromForm("tp")) || 1);
    const dp = Math.trunc(Number(numFromForm("dp")) || 1);
    node.value = String(Math.max(1, dp * tp));
  }

  /** spec tokens 只在开启 spec（MTP / DSpark）时可填；选「不开 spec」时置灰。 */
  function updateSpecAvailability() {
    const on = el("f-spec_type").value !== "none";
    const node = el("f-num_speculative_tokens");
    if (node) {
      node.disabled = !on;
      node.title = on ? "" : "未开启 spec";
    }
    const w = el("fw-num_speculative_tokens");
    if (w) w.classList.toggle("is-disabled", !on);
  }

  /** 按模型/分支禁用不生效的控件,避免「改了没反应」的误导。
   *   - DSA CP:决定 V4 / V4.1 的 wq_b 并行类
   *       (vllm-ascend models/deepseek_v41/model.py:407 与 deepseek_v4 同款判断);
   *       GLM-DSA 与 legacy 没有 wq_b,禁用。
   *   - async scheduling / KV 缓存精度:对所有模型生效,不禁用。
   *  判定用模型的结构特征,与引擎分支选择同源。 */
  function updateControlAvailability() {
    const m = state.currentModel;
    const cfg = modelInnerConfig(m);
    const isV41 = Boolean(cfg.model_type && String(cfg.model_type).toLowerCase() === "deepseek_v41");
    const isV4 = !isV41 && Array.isArray(cfg.compress_ratios) && cfg.compress_ratios.length > 0;
    const gate = (id, enabled, why) => {
      const node = el(id);
      if (!node) return;
      node.disabled = !enabled;
      node.title = enabled ? "" : why;
      const w = el("fw-" + id.slice(2));
      if (w) w.classList.toggle("is-disabled", !enabled);
    };
    gate("f-enable_dsa_cp", isV4 || isV41,
      "DSA CP 只影响 DSV4 系列的 wq_b 并行类;该模型没有 wq_b");
  }

  /** thinking 开关只对 chat 请求方式生效:选「非 chat」时置灰(增量固定 0)。 */
  function updateThinkingAvailability() {
    const chat = el("f-chat_mode").value === "chat";
    const node = el("f-thinking_mode");
    if (node) {
      node.disabled = !chat;
      node.title = chat ? "" : "非 chat(裸 prompt)不走模板,thinking 不生效";
    }
    const w = el("fw-thinking_mode");
    if (w) w.classList.toggle("is-disabled", !chat);
  }

  /** DSA CP 当前值(表单) → state 供权重分片视图读取。
   *  开 = wq_b ReplicatedLinear(复制)，关 = ColumnParallelLinear(÷TP)，
   *  见 vllm_ascend/models/deepseek_v41/model.py:407。 */
  function elsDsaCp() {
    const node = el("f-enable_dsa_cp");
    const on = !node || node.value !== "off";
    state.enableDsaCp = on;
    return on;
  }

  function recompute() {
    syncEpAuto();
    updateSpecAvailability();
    updateThinkingAvailability();
    updateControlAvailability();
    elsDsaCp();
    if (state.weightStatus === "failed") {
      renderWeightNotReady();
      return;
    }
    const input = buildEffInput();
    state.evaluatedQuantization = input.quantization;
    const overrides = {};
    let result = null, error = null;
    try {
      result = KVC.evaluate.evaluateFromConfig(JSON.parse(JSON.stringify(input)), overrides);
    } catch (e) {
      error = String(e.message || e);
    }
    state.result = result;
    state.error = error;
    // 权重未就绪（首次进入 / 换模型 / 换仓库）：先启动或等待权重读取，算出结果等 endWeightLoad 再跑。
    if (state.weightStatus !== "ready") {
      el("error-bar").hidden = true;
      if (KVC.structure && KVC.structure.renderWeightSplit) {
        KVC.structure.renderWeightSplit(buildWeightLoadInput());
      }
      if (state.weightStatus === "loading") {
        renderResultViews(buildWeightLoadInput());
      }
      return;
    }
    if (error) {
      el("error-bar").hidden = false;
      el("error-bar").textContent = "计算失败:" + error;
      KVC.kpi.renderError();
      for (const v of ["kv-memory", "host-memory", "concurrency"]) {
        const node = el(v);
        if (node) node.innerHTML = "";
      }
    } else {
      el("error-bar").hidden = true;
      renderResultViews(result);
      KVC.structure.renderWeightSplit(result);
    }
  }

  /** 权重读取/loading 0 占位上下文：携带完整 tp/ep/num_speculative_tokens，避免首轮漏算 MTP。 */
  function buildWeightLoadInput() {
    const m = state.currentModel;
    const tp = Math.max(1, Math.trunc(numFromForm("tp") || 1));
    const dp = Math.max(1, Math.trunc(numFromForm("dp") || 1));
    const epVal = numFromForm("ep");
    const ep = epVal === 0 ? tp : (epVal !== null && epVal > 0 ? Math.trunc(epVal) : dp * tp);
    const specType = el("f-spec_type") ? el("f-spec_type").value : "none";
    const specVal = numFromForm("num_speculative_tokens");
    const specTokens = specType === "none" ? 0 : (specVal !== null ? Math.trunc(specVal) : 0);
    return {
      model: (m && (m.compute_name || m.name)) || "",
      device_type: el("f-device_type") ? el("f-device_type").value : "950DT",
      num_speculative_tokens: specTokens,
      combinations: [{
        model: (m && (m.compute_name || m.name)) || "",
        tp: tp,
        dp: dp,
        ep: ep,
      }],
    };
  }

  /** 若当前权重仓库已缓存原始张量，按覆盖参数(tp/ep/spec/dsaCp)同步重切片计算每卡 GiB。 */
  function resliceCachedWeightGb(ov) {
    const v = state.currentVariant;
    if (!v || !KVC.checkpoint || !KVC.checkpoint.rowsFromCache) return null;
    const o = ov || {};
    const m = state.currentModel;
    const cfg = modelInnerConfig(m);
    const tp = Math.max(1, Math.trunc(o.tp || numFromForm("tp") || 1));
    const ep = Math.max(1, Math.trunc(o.ep || tp));
    const specTokens = Math.max(0, Math.trunc(o.num_speculative_tokens !== undefined
      ? o.num_speculative_tokens : (numFromForm("num_speculative_tokens") || 0)));
    const cached = KVC.checkpoint.rowsFromCache(v.owner, v.repo, {
      tp: tp,
      ep: ep,
      isMoe: KVC.util.isMoeConfig(cfg),
      mainLayers: Math.trunc(Number(cfg.num_hidden_layers) || 0),
      enableMtp: specTokens > 0,
      modelType: String(cfg.model_type || ""),
      dsaCp: o.enable_dsa_cp !== undefined ? Boolean(o.enable_dsa_cp) : state.enableDsaCp !== false,
      useSequenceParallelMoe: o.use_sequence_parallel_moe !== undefined
        ? Boolean(o.use_sequence_parallel_moe) : Boolean(state.useSequenceParallelMoe),
    });
    if (!cached || !cached.rows || !cached.rows.length) return null;
    const perBytes = cached.rows.reduce((a, r) => a + (Number(r.per_bytes) || 0), 0);
    return perBytes > 0 ? perBytes / 1073741824 : null;
  }

  /** 渲染结果区(KPI / 显存构成 / KV 估算);权重清单加载中时全部显示为 0。 */
  function renderResultViews(kv) {
    state.zeroMode = Boolean(state.weightLoading);
    if (!kv) return;
    KVC.kpi.render(kv);
    KVC.kvMemory.render(kv);
    if (KVC.hostMemory) KVC.hostMemory.render(kv);
    renderModelMeta();
  }


  // ---------- 主题 / 重置 / footer ----------
  function selectByName(name) {
    const want = String(name || "").trim();
    if (!want) return false;
    const fams = FAMILIES.length ? FAMILIES : C.visibleFamilies();
    const pick = (fam, m) => {
      el("family-select").value = fam.name;
      fillModelOptions(fam);
      el("model-select").value = m.name;
      onModelChange();
      return true;
    };
    for (let i = 0; i < fams.length; i++) {
      const fam = fams[i];
      const m = (fam.models || []).find((x) => x.name === want || x.compute_name === want);
      if (m) return pick(fam, m);
    }
    // 模糊回退:日志/Profiling 的模型名常带量化与 MTP 后缀(如
    // DeepSeek-V4-Flash-w8a8-mtp、glm5.1-w8a8-v2)。逐段去尾试匹配,最长前缀
    // 优先;精确比对(忽略大小写)之外再做去连字符/点符的宽松比对(glm5.1 ↔ GLM-5.1)。
    const norm = (s) => String(s).toLowerCase();
    const loose = (s) => norm(s).replace(/[^a-z0-9]/g, "");
    let cur = want;
    while (cur.includes("-")) {
      cur = cur.replace(/-[^-]*$/, "");
      const nc = norm(cur), lc = loose(cur);
      for (const fam of fams) {
        const m = (fam.models || []).find((x) =>
          norm(x.name) === nc || norm(x.compute_name || "") === nc
          || loose(x.name) === lc || loose(x.compute_name || "") === lc);
        if (m) return pick(fam, m);
      }
    }
    return false;
  }

  // 当前设备 die 数(A3=2),applyData 由 dp×tp 反推卡数时用
  function diesNow() { return el("f-device_type").value === "A3" ? 2 : 1; }

  function queryBus() {
    try {
      if (window.parent && window.parent !== window && window.parent.PA && window.parent.PA.query) {
        return window.parent.PA.query;
      }
    } catch (e) { /* 跨域或独立打开 */ }
    return (window.PA && window.PA.query) || null;
  }

  function readServicelog() {
    const q = queryBus();
    if (!q || typeof q.get !== "function") return { ready: false, params: null, available: false };
    const api = q.get("servicelog");
    if (!api || typeof api.get_context !== "function") return { ready: false, params: null, available: false };
    try {
      const ctx = api.get_context() || { ready: false, params: null };
      ctx.available = true;
      return ctx;
    } catch (e) {
      return { ready: false, params: null, available: true };
    }
  }

  function hasLogPayload(data) {
    const src = data && data.source;
    if (src === "servicelog" || src === "servicelog+profiling") return true;
    return data.kv_tokens != null || data.max_conc != null || data.kv_avail_gib != null
      || data.npu_hbm_gib != null || data.weights_take_gib != null || data.non_torch_gib != null
      || (Array.isArray(data.weights_gb) && data.weights_gb.length)
      || (Array.isArray(data.mem_lines) && data.mem_lines.length)
      || data.world_size != null;
  }

  function extractProfilingState(data) {
    return {
      modelId: data.modelId || data.model || null,
      dp: data.dp, tp: data.tp, ep: data.ep,
      source: "profiling",
      // 挂载名(壳把数据组/目录名放 source/label;区分 'profiling'/'refresh' 等控制值)
      name: data.name || (data.source && data.source !== "profiling" && data.source !== "refresh"
        ? String(data.source) : null),
      layers: data.layers,
      form: data.form,
    };
  }

  function hasProfFields(msg) {
    if (!msg) return false;
    return !!(msg.modelId || msg.model || msg.dp != null || msg.tp != null
      || msg.ep != null || msg.layers != null);
  }

  /** 外部数据预填(壳 refresh 信号与查询层 apply 共用):
   *  按 Profiling 摘要 + 服务化日志参数 + 显式参数填充表单并重算。返回模型是否命中内置库。
   *  并行字段原样回填、不做派生/纠错;不自洽值交引擎校验报错。
   *  支持:modelId/model、dp+tp(卡数=dp×tp)、num_npus、ep、quantization、device_type、
   *  input_len、output_len、max_model_len、max_num_batched_tokens、
   *  gpu_memory_utilization、num_speculative_tokens、block_size;
   *  max_num_seqs、async_scheduling、prefix caching 已移除表单输入,不回填。
   *  预填来源记在 state.prefillSource(仅提示用)；Profiling 并行摘要存 state.profiling。 */
  function applyData(data) {
    if (!data || typeof data !== "object") return false;
    if (data.action === "cleared") {
      state.profiling = null;
      state.prefillSource = null;
      state.prefillMiss = null;
      fillFormFromModel();
      scheduleRecompute();
      return false;
    }
    const src = data.source || null;
    const logish = hasLogPayload(data);
    if (src === "servicelog") {
      state.profiling = null;
    } else if (src === "servicelog+profiling" || src === "profiling" || !logish) {
      state.profiling = extractProfilingState(data);
    } else {
      state.profiling = null;
    }
    state.prefillSource = logish ? "servicelog" : (src === "profiling" ? "profiling" : null);
    const modelId = data.modelId || data.model
      || (state.profiling && state.profiling.modelId);
    let modelHit = true;
    if (modelId) modelHit = selectByName(modelId);
    state.prefillMiss = (modelId && !modelHit) ? String(modelId) : null;
    if (data.device_type) {
      el("f-device_type").value = deviceDisplay(String(data.device_type));
      syncChipHbm();
    }
    const tp = Number(data.tp);
    const dp = Number(data.dp);
    if (tp > 0) el("f-tp").value = String(Math.trunc(tp));
    if (dp > 0 && tp > 0) {
      // 外部 dp/tp 二元组:DP 回填,卡数由 DP×TP 推导
      el("f-dp").value = String(Math.trunc(dp));
      state.dpAuto = false;   // 外部显式给 DP → 不再随设备/参考卡数自动重算
      // 带 ep → 视为手动指定;未带 ep → 恢复自动(跟随总卡数)
      if (Number(data.ep) > 0) { el("f-ep").value = String(Math.trunc(Number(data.ep))); state.epAuto = false; }
      else { state.epAuto = true; el("f-ep").value = ""; }
    } else if (Number(data.num_npus) > 0) {
      // 只给卡数时反推 DP = 卡数×die ÷ TP(须在 device_type 更新后计算 diesNow)
      const tpNow = tp > 0 ? Math.trunc(tp) : Math.trunc(Number(el("f-tp").value) || 1);
      const dpFromCards = (Math.trunc(Number(data.num_npus)) * diesNow()) / tpNow;
      if (dpFromCards >= 1 && Number.isInteger(dpFromCards)) {
        el("f-dp").value = String(dpFromCards);
        state.dpAuto = false;
      }
    }
    // 服务化日志/agent 显式给的量化格式:作为覆盖(仓库信息读不到时才生效)
    if (data.quantization && QUANT_OPTIONS.includes(String(data.quantization))) {
      state.quantOverride = Object.assign({}, state.quantOverride || {},
        { quant: String(data.quantization) });
    }
    if (data.expert_dtype) {
      state.quantOverride = Object.assign({}, state.quantOverride || {},
        { expertDtype: String(data.expert_dtype) });
    }
    if (data.kv_cache_dtype) el("f-kv_cache_dtype").value = String(data.kv_cache_dtype);
    if (Number(data.input_len) > 0) el("f-input_len").value = String(Math.trunc(Number(data.input_len)));
    if (data.output_len !== undefined && data.output_len !== null && Number(data.output_len) >= 0) {
      el("f-output_len").value = String(Math.trunc(Number(data.output_len)));
    }
    for (const k of ["max_model_len", "max_num_batched_tokens"]) {
      if (Number(data[k]) > 0) el("f-" + k).value = String(Math.trunc(Number(data[k])));
    }
    // 服务化日志扩展参数:block_size;max_num_seqs、async_scheduling、前缀缓存已移除表单输入,不再回填
    if (Number(data.block_size) > 0) el("f-block_size").value = String(Math.trunc(Number(data.block_size)));
    if (Number(data.gpu_memory_utilization) > 0) {
      el("f-gpu_memory_utilization").value = String(Number(data.gpu_memory_utilization));
    }
    if (data.num_speculative_tokens !== undefined && data.num_speculative_tokens !== null) {
      const n = Math.trunc(Number(data.num_speculative_tokens));
      el("f-num_speculative_tokens").value = String(n);
      if (n <= 0) {
        el("f-spec_type").value = "none";
      } else if (el("f-spec_type").value === "none") {
        el("f-spec_type").value = "mtp";
      }
    }
    // EP 原样回填:携带 ep(含 0=无专家并行)即写入并关闭 epAuto,避免被 syncEpAuto 覆写
    if (data.ep !== undefined && data.ep !== null && data.ep !== ""
        && Number.isFinite(Number(data.ep)) && Number(data.ep) >= 0) {
      el("f-ep").value = String(Math.trunc(Number(data.ep)));
      state.epAuto = false;
    }
    scheduleRecompute();
    return modelHit;
  }

  /** 日志只来自 PA.query.get('servicelog')；Profiling 仍可走消息体非日志字段。 */
  function refreshPrefill(msg) {
    msg = (msg && typeof msg === "object") ? msg : {};
    if (msg.action === "cleared") return applyData({ action: "cleared" });
    const logCtx = readServicelog();
    const logReady = !!(logCtx && logCtx.ready && logCtx.params);
    let keepProf = state.profiling;
    if (msg.clearProfiling) keepProf = null;
    else if (hasProfFields(msg)) keepProf = extractProfilingState(msg);
    const data = {};
    if (keepProf) {
      if (keepProf.modelId) data.modelId = keepProf.modelId;
      if (keepProf.dp != null) data.dp = keepProf.dp;
      if (keepProf.tp != null) data.tp = keepProf.tp;
      if (keepProf.ep != null) data.ep = keepProf.ep;
      if (keepProf.layers != null) data.layers = keepProf.layers;
      if (keepProf.form) data.form = keepProf.form;
    }
    if (logReady) {
      Object.keys(logCtx.params).forEach((k) => { data[k] = logCtx.params[k]; });
      if (logCtx.name) data.name = logCtx.name;
      if (logCtx.slot) data.slot = logCtx.slot;
      data.source = keepProf ? "servicelog+profiling" : "servicelog";
    } else if (logCtx.available) {
      data.source = keepProf ? "profiling" : null;
      if (!keepProf) return applyData({ action: "cleared" });
    } else if (keepProf) {
      data.source = "profiling";
    } else {
      return applyData({ action: "cleared" });
    }
    return applyData(data);
  }

  /** 兼容旧名:壳 postMessage(pae-memory-init)转发。 */

  function initMisc() {
    // 主题无页内切换:嵌入态由壳下发(iframe 初始 ?theme= 参数 + pae-theme 消息),
    // 独立打开走 data-theme="auto" 跟随系统
    const qTheme = new URLSearchParams(location.search).get("theme");
    if (qTheme === "light" || qTheme === "dark") document.body.dataset.theme = qTheme;
    el("btn-reset").addEventListener("click", () => {
      // 有工作台挂载数据时,重置 = 回到挂载预填状态;否则回模型默认
      const prof = state.profiling;
      if (state.prefillSource || (prof && (prof.modelId || Number(prof.dp) > 0 || Number(prof.tp) > 0))) {
        refreshPrefill(prof ? Object.assign({ action: "refresh" }, prof) : { action: "refresh" });
        return;
      }
      fillFormFromModel();
      state.prefillMiss = null;
      scheduleRecompute();
    });
    window.addEventListener("message", (e) => {
      if (e.origin !== location.origin) return;
      const d = e.data;
      if (!d || typeof d !== "object") return;
      if (d.type === "pae-theme" && d.theme) {
        document.body.dataset.theme = d.theme === "dark" ? "dark" : "light";
      }
      if (d.type === "pae-memory-init") refreshPrefill(d);
    });
    try {
      if (window.parent && window.parent !== window) {
        window.parent.addEventListener("pae-query", () => refreshPrefill({ action: "refresh" }));
      }
    } catch (e) { /* 独立打开 */ }
  }

  function init() {
    C.installOfficialVariants();
    C.patchGeneratedModels();
    buildForm();
    buildModelSelects();
    initMisc();
    if (!state.currentModel) onModelChange();
  }

  // 工作台 / MCP 远程写入参数：复用预填逻辑并同步重算
  global.paeApplyParams = over => {
    const modelHit = applyData({ ...(over || {}), source: null });
    recompute();
    return { modelHit };
  };

  global.paePageContext = () => {
    const device = el("f-device_type").value;
    const dies = D.diesPerCard(D.normalizeDeviceFamily(device)) || 1;
    const numeric = ["tp", "dp", "ep", "npu_hbm_gb", "input_len", "output_len", "max_model_len",
      "max_num_batched_tokens", "gpu_memory_utilization", "block_size", "num_speculative_tokens",
      "kv_cache_memory_gb", "aclgraph_count", "cann_gb"];
    const params = Object.fromEntries(numeric.map(key => [key, numFromForm(key)]));
    const ranks = (params.tp || 1) * (params.dp || 1);
    Object.assign(params, {
      model: state.currentModel?.name, weight_repo: el("weight-select").value,
      device_type: device, quantization: state.evaluatedQuantization,
      num_npus: Math.ceil(ranks / dies), num_ranks: ranks, dies_per_card: dies,
      max_num_seqs: state.calculatorMaxSeqs, kv_cache_dtype: el("f-kv_cache_dtype").value,
      chat_mode: el("f-chat_mode").value, thinking_mode: el("f-thinking_mode").value,
      spec_type: el("f-spec_type").value, enable_dsa_cp: state.enableDsaCp,
    });
    const kv = state.result;
    const rank = kv?.combinations?.[0];
    if (rafPending || state.weightStatus !== "ready" || !rank || state.error) return { ready: false, params };
    if (typeof global.KVC?.resultSnapshot !== "function") return { ready: false, params };
    let input = null;
    try { input = JSON.parse(JSON.stringify(buildEffInput())); } catch (e) { input = null; }
    const result = global.KVC.resultSnapshot(kv, input, null);
    if (!result || result.error) return { ready: false, params };
    return { ready: true, params, result };
  };

  KVC.app = {
    beginWeightLoad: beginWeightLoad,
    weightLoadProgress: weightLoadProgress,
    endWeightLoad: endWeightLoad,
    onWeightCaps: onWeightCaps,
    resliceCachedWeightGb: resliceCachedWeightGb,
    state, init, recompute, buildEffInput, selectModel: onModelChange,
    selectByName, applyData, refreshPrefill, readServicelog };
})(globalThis);

document.addEventListener("DOMContentLoaded", () => KVC.app.init());
