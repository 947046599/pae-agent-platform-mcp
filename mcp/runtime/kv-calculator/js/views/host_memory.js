/* host_memory.js — 单卡显存构成(移植 Eco-Sphere/infer-memory-visualizer 的显存台账)。
 *
 * 原工具口径:权重(safetensors header 求和)+ KV 需求(tokens×并发)+ peak activation + HCCL
 *   + NPU graph memory + CANN + Device OS。
 * 本页按 vLLM worker 的实际记账口径修正:
 *   权重      → 逐模块结构推导(vLLM-Ascend 并行类),不用通用 ÷TP;
 *   KV        → vLLM 块池(num_gpu_blocks × 每 block 字节),不用 tokens×并发需求;
 *   peak activation → 引擎实测校准值(原公式漏 attention workspace / draft);
 *   非 torch  → 引擎 non-torch(已含 CANN/HCCL/torch 非托管),HCCL 各项作参考明细;
 *   NPU graph → 按 npu_graph_count÷5×0.27 GB(实测 950DT 8 卡 ≈3.89 GiB);
 *   Device OS → 引擎 OS 预留(名义 HBM − 设备可见);
 * 并在末尾给出 prefix cache = 0 的最大并发推导(原工具没有并发预估)。 */
;(function (global) {
  "use strict";
  const KVC = (global.KVC = global.KVC || {});
  const F = KVC.format;
  const { dget, numOrNull: num, innerConfig: utilInnerConfig, isMoeConfig } = KVC.util;

  let activePdTab = "prefill";
  let lastRenderedKv = null;
  let concDetailsOpen = false;

  function getActiveTab() { return activePdTab; }

  function setActiveTab(tab) {
    const next = tab === "decode" ? "decode" : "prefill";
    if (next === activePdTab) return;
    activePdTab = next;
    if (lastRenderedKv) {
      if (KVC.kpi && typeof KVC.kpi.render === "function") KVC.kpi.render(lastRenderedKv);
      render(lastRenderedKv);
    }
  }

  function bindConcurrencyTabs(cc) {
    if (!cc || cc.__pdTabBound || typeof cc.addEventListener !== "function") return;
    cc.__pdTabBound = true;
    cc.addEventListener("click", (e) => {
      const sum = e && e.target && typeof e.target.closest === "function"
        ? e.target.closest("details.conc-details > summary") : null;
      if (sum) {
        const det = sum.parentElement;
        if (det) concDetailsOpen = !Boolean(det.open);
        return;
      }
      const t = e && e.target && typeof e.target.closest === "function"
        ? e.target.closest("[data-pd-tab]") : null;
      if (!t) return;
      const tab = t.getAttribute ? t.getAttribute("data-pd-tab") : (t.dataset && t.dataset.pdTab);
      if (tab) setActiveTab(tab);
    });
  }

  function activeInnerCfg() {
    const st = KVC.app && KVC.app.state;
    if (!st) return {};
    if (KVC.catalog && KVC.catalog.activeInnerConfig) return KVC.catalog.activeInnerConfig(st.currentModel, st);
    const raw = (st.currentModel && st.currentModel.model_config)
      || (st.currentVariant && st.currentVariant.config) || null;
    return raw ? utilInnerConfig(raw) : {};
  }

  /** Max Concurrency 之后的显存组成卡片:与 KPI 同在一个 4 列栅格里,幂等替换原有 .mem-kpi 卡片。
   *  item = [label, value, color, display?, sub?];后两项可覆盖默认的 GiB / 百分比。 */
  function renderMetrics(items, total) {
    const host = document.getElementById("kpi-tiles");
    if (!host) return;
    // 幂等清理：先移除上次 renderMetrics 追加的 .mem-kpi 卡片，避免单独调用 hostMemory.render 时重复累加
    if (typeof host.querySelectorAll === "function") {
      const prev = host.querySelectorAll(".mem-kpi");
      if (prev && prev.length) {
        prev.forEach((node) => {
          if (node && typeof node.remove === "function") node.remove();
          else if (node && node.parentNode) node.parentNode.removeChild(node);
        });
      }
    }
    const cards = items.map((it) => {
      const label = String(it[0]);
      const val = Number(it[1]) || 0;
      const color = it[2];
      const pct = total > 0 ? (val / total * 100).toFixed(1) : "0.0";
      const display = it[3] !== undefined ? String(it[3])
        : F.fmtNum(val, 3) + " GiB";
      const sub = it[4] !== undefined ? String(it[4]) : `${pct}% of total`;
      return `<div class="kpi mem-kpi" style="--accent:${F.escapeAttr(color)}">` +
        `<span class="kpi-label">${F.escapeHtml(label)}</span>` +
        `<div class="kpi-row"><span class="kpi-value mid">${F.escapeHtml(display)}</span></div>` +
        (sub ? `<div class="kpi-row sub"><span class="kpi-sub">${F.escapeHtml(sub)}</span></div>` : "") +
        `</div>`;
    }).join("");
    if (typeof host.insertAdjacentHTML === "function") host.insertAdjacentHTML("beforeend", cards);
    else host.innerHTML += cards;
  }

  /** 最大并发预估(步骤表):PD 分离双 Sheet（P 节点 / D 节点），使用纯数学 LaTeX 公式（= 处自动换行）与通俗中文说明。zero=true 时置 0 占位。 */
  function renderConcurrency(kv, c, zero) {
    const cc = document.getElementById("concurrency");
    if (!cc) return;
    const ec = dget(c, "effective_concurrency", null);
    const sw0 = ec && ec.sweep && ec.sweep.length ? ec.sweep[0] : null;
    const rm = dget(c, "runtime_meta", null) || {};
    const pd = (!zero && c.pd_concurrency) ? c.pd_concurrency : null;
    const isV4 = Boolean(c.v4_layout);
    const isV41 = Boolean(c.v41_layout);
    const dpEff = Math.max(1, Math.trunc(c.dp || 1));
    const nb = zero ? 0 : (num(c.num_blocks) || 0);
    const bs = zero ? 0 : (num(c.block_size) || 0);
    const bpb = zero ? 0 : (num(c.bytes_per_block) || 0);
    const usableNb = zero ? 0 : (nb > 0 ? nb - 1 : 0);
    const inputLen = zero ? 0 : (num(kv.input_len) || 0);
    const outputLen = zero ? 0 : (num(kv.output_len) || 0);
    const mml = zero ? 0 : (num(kv.max_model_len) || num(c.max_model_len) || 0);
    const specTok = zero ? 0 : Math.max(0, Math.trunc(num(kv.num_speculative_tokens) || 0));
    const numTxt = (v) => Number(v || 0).toLocaleString("en-US");
    const availGb = zero ? 0 : (num(c.available_kv_gb) || 0);
    const L = KVC.latex || null;
    const texInline = (t) => (L ? L.render(t) : `<code>${F.escapeHtml(t)}</code>`);
    const texBlock = (t) => {
      const isCont = /^\s*[=+]/.test(String(t || ""));
      const cls = isCont ? "kvc-math-line m-cont" : "kvc-math-line";
      return L
        ? `<div class="${cls}">${L.render(t, { display: true })}</div>`
        : `<div class="${cls}"><code>${F.escapeHtml(t)}</code></div>`;
    };

    const step = (name, desc, texLines, valueHtml, opts) => {
      const o = opts || {};
      const cls = o.strong ? ' class="budget-strong"' : "";
      const mathHtml = (texLines || []).map((t) => texBlock(t)).join("");
      const body =
        (desc ? `<div class="conc-step-desc">${F.escapeHtml(desc)}</div>` : "")
        + (mathHtml ? `<div class="conc-math-group">${mathHtml}</div>` : "")
        + (o.subnoteHtml ? `<div class="conc-subnote">${o.subnoteHtml}</div>` : "");
      return `<tr${cls}><td style="text-align:left">${F.escapeHtml(name)}</td>`
        + `<td style="text-align:left">${body}</td>`
        + `<td>${valueHtml}</td></tr>`;
    };

    function sumPartsLines(lhsSym, parts, totalVal) {
      const nz = parts.filter((x) => x.val > 0);
      const list = nz.length ? nz : [parts[0]];
      const symExpr = list.map((x) => x.sym).join(" + ");
      const numExpr = list.map((x) => numTxt(x.val)).join(" + ");
      const lines = [
        `${lhsSym} = ${symExpr}`,
        `= ${numExpr} = ${numTxt(totalVal)}`,
      ];
      const legend = list.map((x) => `${x.label} (${numTxt(x.val)} 块)`).join("、");
      return { lines, legend };
    }

    function fitConcurrencyTex(roleSub, admVal, heldVal, fitRankVal, totalVal) {
      const admSym = `B_{${roleSub},\\text{adm}}`;
      const heldSym = roleSub === "P" ? `B_{P,\\text{hold}}` : `B_{D,\\text{peak}}`;
      const rankSym = `C_{${roleSub},\\text{rank}}`;
      const totSym = `C_{${roleSub}}`;
      const baseFormula = `${rankSym} = \\min\\left(1 + \\left\\lfloor \\frac{N_{\\text{avail}} - ${admSym}}{${heldSym}} \\right\\rfloor,\\, \\left\\lfloor \\frac{N_{\\text{avail}}}{${heldSym}} \\right\\rfloor\\right)`;
      if (zero || heldVal <= 0 || usableNb <= 0 || usableNb < admVal || usableNb < heldVal) {
        let subnote = "";
        if (!zero && usableNb < admVal) {
          subnote = `可用块数（${numTxt(usableNb)}）小于准入所需块数（${numTxt(admVal)}），无法准入，单卡并发为 0。`;
        } else if (!zero && (heldVal <= 0 || usableNb < heldVal)) {
          subnote = `可用块数（${numTxt(usableNb)}）不足以容纳单请求峰值（${numTxt(heldVal)}），单卡并发为 0。`;
        }
        return {
          lines: [
            baseFormula,
            `= 0`,
            `${totSym} = ${rankSym} \\times \\text{DP} = 0 \\times ${numTxt(dpEff)} = ${numTxt(totalVal)}`,
          ],
          subnote,
        };
      }
      return {
        lines: [
          baseFormula,
          `= \\min\\left(1 + \\left\\lfloor \\frac{${numTxt(usableNb)} - ${numTxt(admVal)}}{${numTxt(heldVal)}} \\right\\rfloor,\\, \\left\\lfloor \\frac{${numTxt(usableNb)}}{${numTxt(heldVal)}} \\right\\rfloor\\right) = ${numTxt(fitRankVal)}`,
          `${totSym} = ${rankSym} \\times \\text{DP} = ${numTxt(fitRankVal)} \\times ${numTxt(dpEff)} = ${numTxt(totalVal)}`,
        ],
        subnote: "",
      };
    }

    const tabBar = `<div class="pd-tabs" role="tablist" aria-label="PD 分离并发预估切换">` +
      `<button type="button" class="pd-tab${activePdTab === "prefill" ? " active" : ""}" role="tab" aria-selected="${activePdTab === "prefill" ? "true" : "false"}" data-pd-tab="prefill">P 节点最大并发预估</button>` +
      `<button type="button" class="pd-tab${activePdTab === "decode" ? " active" : ""}" role="tab" aria-selected="${activePdTab === "decode" ? "true" : "false"}" data-pd-tab="decode">D 节点最大并发预估</button>` +
      `</div>`;

    const rows = [];
    const bpbMib = bpb > 0 ? F.fmtNum(bpb / (1024 * 1024), 2) : "0";
    const poolLines = bpb > 0
      ? [
        `N_{\\text{total}} = \\left\\lfloor \\frac{M_{\\text{kv}}}{S_{\\text{blk}}} \\right\\rfloor`,
        `= \\left\\lfloor \\frac{${F.fmtNum(availGb, 2)}\\text{ GiB}}{${bpbMib}\\text{ MiB}} \\right\\rfloor = ${numTxt(nb)}`,
        `N_{\\text{avail}} = \\max(0,\\, N_{\\text{total}} - 1) = \\max(0,\\, ${numTxt(nb)} - 1) = ${numTxt(usableNb)}`,
      ]
      : [
        `N_{\\text{total}} = 0`,
        `N_{\\text{avail}} = 0`,
      ];
    rows.push(step(
      "KV Cache block数",
      "将单卡可用 KV 显存（M_kv）按单块大小（S_blk）切分得总块数（N_total），再扣除 1 个系统保留空块得可调度块数（N_avail）。",
      poolLines,
      `<b>${numTxt(nb)} 块</b><div class="conc-subval">可用 ${numTxt(usableNb)} 块</div>`
    ));

    let smValue = 0;
    let smLabel = "可容纳最长token";
    let smFormulaHtml = "";
    let smNoteHtml = "";

    if (activePdTab === "prefill") {
      const p = pd && pd.prefill ? pd.prefill : null;
      const effPrompt = zero ? 0 : (p ? p.effective_prompt_tokens : inputLen);
      const truncated = Boolean(p && p.truncated);
      const pAdm = zero ? 0 : (p ? p.admission_required_blocks : 0);
      const chk1 = zero ? 0 : (p ? p.check1_blocks : 0);
      const chk2 = zero ? 0 : (p ? p.check2_blocks : 0);
      const mChunk = zero ? 0 : (p ? p.multi_chunk_peak_blocks : 0);
      const pHeld = zero ? 0 : (p ? p.resident_held_blocks : 0);
      const rd = (p && p.resident_detail) ? p.resident_detail : { full_blocks: 0, swa_blocks: 0, state_blocks: 0, overhead_blocks: 0 };
      const pFitRank = zero ? 0 : (p ? p.blocks_fit_per_rank : 0);
      const pTotal = zero ? 0 : (p ? p.total_concurrency : 0);

      rows.push(step(
        "P 节点有效输入长度",
        truncated
          ? "有状态模型（压缩缓存或线性注意力）需将输入末尾 1 个 token 留给 D 节点续算，因此 P 节点有效输入长度（L_P）比输入长度（L_in）少 1。"
          : "P 节点只计算输入提示词（L_in），不包含输出长度。",
        [
          truncated
            ? `L_P = L_{\\text{in}} - 1 = ${numTxt(inputLen)} - 1 = ${numTxt(effPrompt)}`
            : `L_P = L_{\\text{in}} = ${numTxt(effPrompt)}`,
        ],
        `<b>${numTxt(effPrompt)} tokens</b>`
      ));

      rows.push(step(
        "P 节点准入峰值占用",
        "取全序列准入（B_full）、首块分配（B_chunk1）与分块推进峰值（B_peak）中的最大值作为准入峰值。",
        [
          `B_{P,\\text{adm}} = \\max(B_{\\text{full}},\\, B_{\\text{chunk1}},\\, B_{\\text{peak}})`,
          `= \\max(${numTxt(chk1)},\\, ${numTxt(chk2)},\\, ${numTxt(mChunk)}) = ${numTxt(pAdm)}`,
        ],
        `<b>${numTxt(pAdm)} 块</b>`
      ));

      const pureFullRes = !zero && bs > 0
        && rd.swa_blocks === 0 && rd.state_blocks === 0 && rd.overhead_blocks === 0
        && pHeld === Math.ceil(effPrompt / bs);
      let resLines;
      let resSubnote = "";
      if (pureFullRes) {
        resLines = [
          `B_{P,\\text{hold}} = \\left\\lceil \\frac{L_P}{b} \\right\\rceil = \\left\\lceil \\frac{${numTxt(effPrompt)}}{${numTxt(bs)}} \\right\\rceil = ${numTxt(pHeld)}`,
        ];
      } else {
        const summed = sumPartsLines("B_{P,\\text{hold}}", [
          { sym: "B_{\\text{full}}", label: "全量层", val: rd.full_blocks },
          { sym: "B_{\\text{swa}}", label: "滑窗层", val: rd.swa_blocks },
          { sym: "B_{\\text{state}}", label: "状态块", val: rd.state_blocks },
          { sym: "B_{\\text{lin}}", label: "线性状态", val: rd.overhead_blocks },
        ], pHeld);
        resLines = summed.lines;
        resSubnote = `组成明细：${summed.legend}。`;
      }
      const resDesc = rd.swa_blocks > 0
        ? `Prefill 完成后自动回收滑动窗口外的旧块（单块容量 b = ${numTxt(bs)} tokens），其余 KV 暂留显存直至 D 节点拉取结束。`
        : `Prefill 完成后输入 KV 继续常驻显存（单块容量 b = ${numTxt(bs)} tokens），等待 D 节点拉取完毕后释放。`;
      rows.push(step("Prefill 待传输常驻占用", resDesc, resLines, `<b>${numTxt(pHeld)} 块</b>`, { subnoteHtml: resSubnote }));

      const pFit = fitConcurrencyTex("P", pAdm, pHeld, pFitRank, pTotal);
      rows.push(step(
        "P 节点预估最大并发",
        "单卡并发 C_{P,rank} 需同时满足：末位请求准入时不超准入峰值，且全部在途请求常驻块总和不超过可用块数；再乘以 DP 副本数得到整机并发。",
        pFit.lines,
        `<b>${numTxt(pTotal)} 个</b>`,
        { strong: true, subnoteHtml: F.escapeHtml(pFit.subnote) }
      ));

      smLabel = "P 节点可容纳最长token";
      const smP = (p && p.single_max_detail) ? p.single_max_detail : null;
      smValue = zero ? 0 : (p && p.single_max_tokens != null ? p.single_max_tokens : 0);
      if (!zero && smP && smP.max_tokens !== undefined) {
        const mmlCond = mml > 0 ? ",\\quad L \\le L_{\\max}" : "";
        smFormulaHtml =
          `<div class="conc-step-desc">满足准入峰值与常驻占用均不超过可用块数的最大序列长度 L：</div>`
          + texBlock(`B_{P,\\text{adm}}(L) \\le N_{\\text{avail}},\\quad B_{P,\\text{hold}}(L) \\le N_{\\text{avail}}${mmlCond}`)
          + texBlock(`L_{\\max,P} = ${numTxt(smValue)}`);
        smNoteHtml = `当 L = ${numTxt(smValue)} tokens 时：准入峰值 ${numTxt(smP.adm_blocks)} 块、待传输常驻 ${numTxt(smP.held_blocks)} 块（均 ≤ 可用 ${numTxt(usableNb)} 块`
          + (mml > 0 ? `，且上限 max_model_len = ${numTxt(mml)}` : "") + "）。";
      } else {
        const poolTokens = nb * bs;
        smFormulaHtml = texBlock(
          mml > 0
            ? `L_{\\max,P} = \\min(N_{\\text{total}} \\times b,\\, L_{\\max}) = \\min(${numTxt(poolTokens)},\\, ${numTxt(mml)}) = ${numTxt(smValue)}`
            : `L_{\\max,P} = N_{\\text{total}} \\times b = ${numTxt(nb)} \\times ${numTxt(bs)} = ${numTxt(smValue)}`
        );
      }
    } else {
      const d = pd && pd.decode ? pd.decode : null;
      const steady = zero ? 0 : (d ? d.end_held_blocks : (sw0 ? num(sw0.steady_blocks) || 0 : (num(c.per_request_blocks) || 0)));
      const dAdm = zero ? 0 : (d ? d.remote_adm_blocks : 0);
      const extComp = zero ? 0 : (d ? d.ext_computed_tokens : inputLen);
      const dd = (d && d.remote_adm_detail) ? d.remote_adm_detail : { full_blocks: 0, swa_blocks: 0, state_blocks: 0, overhead_blocks: 0 };
      const dStart = zero ? 0 : (d ? d.start_held_blocks : steady);
      const dEnd = zero ? 0 : (d ? d.end_held_blocks : steady);
      const dPeak = zero ? 0 : (d ? d.peak_held_blocks : steady);
      const peakCtx = zero ? 0 : (d ? d.peak_context_len : (inputLen + outputLen));
      const sawDelta = zero ? 0 : (d ? d.sawtooth_delta : 0);
      const dFitRank = zero ? 0 : (d ? d.blocks_fit_per_rank : 0);
      const dTotal = zero ? 0 : (d ? d.total_concurrency : 0);
      const finalCtx = zero ? 0 : (d ? d.final_context_tokens : (inputLen + outputLen));

      const pureFullAdm = !zero && bs > 0
        && dd.swa_blocks === 0 && dd.state_blocks === 0 && dd.overhead_blocks === 0
        && dAdm === (extComp > 0 ? Math.ceil(extComp / bs) : 0);
      let admLines;
      let admSubnote = "";
      if (pureFullAdm) {
        const lenSym = extComp !== inputLen ? "L_{\\text{ext}}" : "L_{\\text{in}}";
        admLines = [
          `B_{D,\\text{adm}} = \\left\\lceil \\frac{${lenSym}}{b} \\right\\rceil = \\left\\lceil \\frac{${numTxt(extComp)}}{${numTxt(bs)}} \\right\\rceil = ${numTxt(dAdm)}`,
        ];
      } else {
        const summedAdm = sumPartsLines("B_{D,\\text{adm}}", [
          { sym: "B_{\\text{full}}", label: "全量层", val: dd.full_blocks },
          { sym: "B_{\\text{swa}}", label: "滑窗保留", val: dd.swa_blocks },
          { sym: "B_{\\text{state}}", label: "状态块", val: dd.state_blocks },
          { sym: "B_{\\text{lin}}", label: "线性状态", val: dd.overhead_blocks },
        ], dAdm);
        admLines = summedAdm.lines;
        admSubnote = `组成明细：${summedAdm.legend}。`;
      }
      rows.push(step(
        "接收远端 KV 时的准入占用",
        `异步拉取 P 节点传来的 ${numTxt(extComp)} tokens 历史 KV（单块容量 b = ${numTxt(bs)}），准入时不预留前瞻槽位，滑窗层直接跳过窗口外旧块。`,
        admLines,
        `<b>${numTxt(dAdm)} 块</b>`,
        { subnoteHtml: admSubnote }
      ));

      const specSym = specTok > 0 ? " + 2\\cdot\\text{spec}" : "";
      const specVal = specTok > 0 ? ` + 2 \\times ${numTxt(specTok)}` : "";
      let endDesc = `生成结束时总上下文长度 L_total = ${numTxt(finalCtx)} tokens（输入 ${numTxt(inputLen)} + 输出 ${numTxt(outputLen)}）`
        + (specTok > 0 ? `，开启推测解码时需额外预留 2 × ${numTxt(specTok)} 个前瞻槽位。` : "。");
      let endTexLines = [];
      let endSubnoteHtml = "";

      if (isV41) {
        const v41 = c.v41_layout || {};
        const asyncOnV41 = "async_scheduling" in v41 ? Boolean(v41.async_scheduling) : true;
        const stateTerm = zero ? 0 : (num(v41.state_blocks_per_request) || 0);
        const swaGroups = zero ? 0 : (num(v41.sliding_window_groups) || 0);
        const win = zero ? 0 : (num(v41.sliding_window) || 128);
        const needSlot = zero ? 0 : (finalCtx + 2 * specTok);
        const alloc = (bs > 0 && needSlot > 0) ? Math.ceil(needSlot / bs) : 0;
        const proc = zero ? 0 : Math.max(0, asyncOnV41 ? (finalCtx - 2 - specTok) : (finalCtx - 1));
        const skipped = (bs > 0 && win > 0) ? Math.floor(Math.max(0, proc - win + 1) / bs) : 0;
        endDesc += ` 全量层与环形状态（B_state）保留全部块，G_swa = ${numTxt(swaGroups)} 组滑窗层自动回收窗口（W = ${numTxt(win)} tokens）外的旧块。`;
        const stateSym = stateTerm > 0 ? " + B_{\\text{state}}" : "";
        const stateNum = stateTerm > 0 ? ` + ${numTxt(stateTerm)}` : "";
        endTexLines = [
          `B_{D,\\text{end}} = \\left\\lceil \\frac{L_{\\text{total}}${specSym}}{b} \\right\\rceil${stateSym}`,
          `+ G_{\\text{swa}} \\cdot \\left(\\left\\lceil \\frac{L_{\\text{total}}${specSym}}{b} \\right\\rceil - \\left\\lfloor \\frac{\\max(0,\\, L_{\\text{proc}} - W + 1)}{b} \\right\\rfloor\\right)`,
          `= ${numTxt(alloc)}${stateNum} + ${numTxt(swaGroups)} \\times (${numTxt(alloc)} - ${numTxt(skipped)}) = ${numTxt(dEnd)}`,
        ];
        const boundaryTex = asyncOnV41
          ? `L_{\\text{proc}} = L_{\\text{total}} - 2 - \\text{spec} = ${numTxt(finalCtx)} - 2 - ${numTxt(specTok)} = ${numTxt(proc)}`
          : `L_{\\text{proc}} = L_{\\text{total}} - 1 = ${numTxt(finalCtx)} - 1 = ${numTxt(proc)}`;
        endSubnoteHtml = `${asyncOnV41 ? "异步" : "同步"}调度回收边界：${texInline(boundaryTex)}`;
      } else if (isV4) {
        const asyncOnV4 = "async_scheduling" in rm ? Boolean(rm.async_scheduling) : true;
        const inFlight = asyncOnV4 ? (1 + specTok) : 0;
        endDesc += " 对 6 个分组分别按各自块大小（b_g）向上取整分配，并减去 4 个带窗口分组中已滑出窗口的旧块（S_g）。";
        endTexLines = [
          `B_{D,\\text{end}} = \\sum_{g=1}^{6} \\left(\\left\\lceil \\frac{L_{\\text{total}}${specSym}}{b_g} \\right\\rceil - S_g\\right)`,
          `= ${numTxt(dEnd)}`,
        ];
        const sd = dget(c.v4_layout, "steady_dims", null) || {};
        const gb = (v) => numTxt(num(v) || 0);
        if (sd.mla_block) {
          endSubnoteHtml = `各分组块大小：主 MLA c4（${gb(sd.mla_block * 4)} tokens）、主 MLA c128（${gb(sd.mla_block * 128)} tokens）、`
            + `SWA（${gb(sd.swa_block)} tokens，2 组，窗口 ${gb(sd.window)}）、`
            + `c4 状态（${gb(sd.c4_block)} tokens，窗口 ${gb(sd.c4_window)}）、`
            + `c128 状态（${gb(sd.c128_block)} tokens，窗口 ${gb(sd.c128_window)}）；${asyncOnV4 ? "异步" : "同步"}在飞保护 ${numTxt(inFlight)} tokens。`;
        }
      } else {
        const overheadRt = zero ? 0 : (num(rm.overhead_runtime) || 0);
        const swMeta = (!zero && rm.sliding_window) ? rm.sliding_window : null;
        if (swMeta) {
          const fg = num(swMeta.full_groups) || 1;
          const sg = num(swMeta.sliding_groups) || 0;
          const swaHeld = num(swMeta.swa_held_per_group) || 0;
          const win = num(swMeta.window) || 512;
          const fullAlloc = bs > 0 ? Math.ceil((finalCtx + 2 * specTok) / bs) : 0;
          const ohSym = overheadRt > 0 ? " + B_{\\text{lin}}" : "";
          const ohNum = overheadRt > 0 ? ` + ${numTxt(overheadRt)}` : "";
          endDesc += ` 其中全量注意分组数 G_full = ${numTxt(fg)}，滑窗分组数 G_swa = ${numTxt(sg)}，单组滑窗当前持有 B_swa,1 = ${numTxt(swaHeld)} 块。`;
          endTexLines = [
            `B_{D,\\text{end}} = G_{\\text{full}} \\cdot \\left\\lceil \\frac{L_{\\text{total}}${specSym}}{b} \\right\\rceil + G_{\\text{swa}} \\cdot B_{\\text{swa},1}${ohSym}`,
            `= ${numTxt(fg)} \\times ${numTxt(fullAlloc)} + ${numTxt(sg)} \\times ${numTxt(swaHeld)}${ohNum} = ${numTxt(dEnd)}`,
          ];
          endSubnoteHtml = `每组滑窗窗口 ${numTxt(win)} tokens，每块 ${numTxt(bs)} tokens`
            + (swMeta.kv_backing_mode === "v1_per_layer_scaled"
              ? `；已按 V1 非共享池系数 ×${swMeta.kv_budget_scale} 折算可用块数` : "");
        } else {
          const ohSym = overheadRt > 0 ? " + B_{\\text{lin}}" : "";
          const ohNum = overheadRt > 0 ? ` + ${numTxt(overheadRt)}` : "";
          if (overheadRt > 0) endDesc += ` 另含固定线性状态占用 B_lin = ${numTxt(overheadRt)} 块。`;
          endTexLines = [
            `B_{D,\\text{end}} = \\left\\lceil \\frac{L_{\\text{in}} + L_{\\text{out}}${specSym}}{b} \\right\\rceil${ohSym}`,
            `= \\left\\lceil \\frac{${numTxt(inputLen)} + ${numTxt(outputLen)}${specVal}}{${numTxt(bs)}} \\right\\rceil${ohNum} = ${numTxt(dEnd)}`,
          ];
        }
      }
      rows.push(step("单请求生成结束时的 KV 占用", endDesc, endTexLines, `<b>${numTxt(dEnd)} 块</b>`, { subnoteHtml: endSubnoteHtml }));

      rows.push(step(
        "生成全过程单请求最高占用",
        sawDelta > 0
          ? "从输入长度（L_in）增长到生成结束（L_total）期间，滑窗块释放前会出现短暂高点，按全程最高占用计算可避免触发抢占。"
          : "从输入长度（L_in）增长到生成结束（L_total）期间占用量单调上升，在生成结束时达到最高值。",
        [
          `B_{D,\\text{peak}} = \\max_{L \\in [${numTxt(inputLen)},\\, ${numTxt(finalCtx)}]} B(L) = ${numTxt(dPeak)}`,
        ],
        `<b>${numTxt(dPeak)} 块</b>`,
        {
          subnoteHtml: `峰值出现在 L = ${numTxt(peakCtx)} tokens；起始占用 ${numTxt(dStart)} 块 → 终态占用 ${numTxt(dEnd)} 块`
            + (sawDelta > 0 ? `（过程中高出终态 +${numTxt(sawDelta)} 块）` : ""),
        }
      ));

      const dFit = fitConcurrencyTex("D", dAdm, dPeak, dFitRank, dTotal);
      rows.push(step(
        "D 节点预估最大并发",
        "单卡并发 C_{D,rank} 需同时保证：新请求接收准入时有足够空闲块，且所有请求同时达到全过程最高占用时不超限；再乘以 DP 副本数得到整机并发。",
        dFit.lines,
        `<b>${numTxt(dTotal)} 个</b>`,
        { strong: true, subnoteHtml: F.escapeHtml(dFit.subnote) }
      ));

      smLabel = "D 节点可容纳最长token";
      const smD = (d && d.single_max_detail) ? d.single_max_detail : null;
      smValue = zero ? 0 : (d && d.single_max_tokens != null ? d.single_max_tokens : 0);
      if (!zero && smD && smD.max_tokens !== undefined) {
        const mmlCond = mml > 0 ? ",\\quad L \\le L_{\\max}" : "";
        smFormulaHtml =
          `<div class="conc-step-desc">满足接收准入与解码占用均不超过可用块数的最大序列长度 L：</div>`
          + texBlock(`B_{D,\\text{adm}}(L) \\le N_{\\text{avail}},\\quad B_{D,\\text{dec}}(L) \\le N_{\\text{avail}}${mmlCond}`)
          + texBlock(`L_{\\max,D} = ${numTxt(smValue)}`);
        smNoteHtml = `当 L = ${numTxt(smValue)} tokens 时：接收准入 ${numTxt(smD.adm_blocks)} 块、解码占用 ${numTxt(smD.held_blocks)} 块（均 ≤ 可用 ${numTxt(usableNb)} 块`
          + (mml > 0 ? `，且上限 max_model_len = ${numTxt(mml)}` : "") + "）。";
      } else {
        const poolTokens = nb * bs;
        smFormulaHtml = texBlock(
          mml > 0
            ? `L_{\\max,D} = \\min(N_{\\text{total}} \\times b,\\, L_{\\max}) = \\min(${numTxt(poolTokens)},\\, ${numTxt(mml)}) = ${numTxt(smValue)}`
            : `L_{\\max,D} = N_{\\text{total}} \\times b = ${numTxt(nb)} \\times ${numTxt(bs)} = ${numTxt(smValue)}`
        );
      }
    }

    const tplTok = (!zero && KVC.app && KVC.app.state)
      ? Math.max(0, Math.trunc(Number(KVC.app.state.chatTemplateTokens) || 0))
      : 0;
    const displayInputLen = (!zero && tplTok > 0 && inputLen > tplTok) ? (inputLen - tplTok) : inputLen;

    const vizHtml = KVC.concurrencyCharts
      ? KVC.concurrencyCharts.render({
        kv, c, pd, activeTab: activePdTab, dp: dpEff,
        nb, usableNb, bs, bpb, availGb, inputLen, displayInputLen, templateTokens: tplTok, outputLen, mml, zero,
      })
      : "";

    cc.innerHTML =
      tabBar +
      vizHtml +
      `<div class="conc-note">注：实际最大并发受 max_num_seqs 和 max_concurrency 等参数限制</div>` +
      `<details class="conc-details"${concDetailsOpen ? " open" : ""}>` +
      `<summary>详细计算公式</summary>` +
      `<table class="data budget-table conc-table"><colgroup><col style="width:22%"><col style="width:60%">` +
      `<col style="width:18%"></colgroup><thead><tr>` +
      `<th style="text-align:left">计算步骤</th><th style="text-align:left">公式与过程说明</th>` +
      `<th>结果</th></tr></thead><tbody>${rows.join("")}</tbody></table>` +
      `<div class="single-max">` +
      `<div class="sm-head">${F.escapeHtml(smLabel)}</div>` +
      `<div class="sm-value">${numTxt(smValue)}</div>` +
      `<div class="sm-formula">${smFormulaHtml}</div>` +
      (smNoteHtml ? `<div class="conc-subnote">${F.escapeHtml(smNoteHtml)}</div>` : "") +
      `</div>` +
      `</details>`;
    bindConcurrencyTabs(cc);
  }

  function render(kv) {
    lastRenderedKv = kv;
    const host = document.getElementById("host-memory");
    if (!host) return;
    const c = (kv.combinations && kv.combinations[0]) || null;
    if (!c) { host.innerHTML = ""; return; }
    const zero = Boolean(KVC.app && KVC.app.state && KVC.app.state.zeroMode);

    const mc = (!zero && c.mem_components) ? c.mem_components : null;
    const rm = dget(c, "runtime_meta", null) || {};
    const cfg = activeInnerCfg();
    const dp = mc ? mc.dp : Math.max(1, Math.trunc(c.dp || 1));
    const tp = mc ? mc.tp : Math.max(1, Math.trunc(c.tp || 1));
    const ep = mc ? mc.ep : Math.max(1, Math.trunc(c.ep || c.tp || 1));
    const deviceHbm = num(kv.npu_hbm_gb) || 0;
    const GIB = 1024 * 1024 * 1024;
    const mnbts = zero ? 0 : (mc ? mc.mnbts : (num(rm.max_num_batched_tokens) || 8192));
    const maxBS = mc ? mc.maxBS : Math.trunc(num(rm.mns_per_rank) || 64);

    const hidden = zero ? 0 : (mc ? mc.hidden : (num(cfg.hidden_size) || 0));
    const topk = mc ? mc.topk : (num(cfg.num_experts_per_tok) || num(cfg.moe_topk)
      || num(cfg.num_experts_per_token) || num(cfg.moe_top_k) || 0);
    const nExp = mc ? mc.nExp : (num(cfg.n_routed_experts) || num(cfg.num_experts)
      || num(cfg.num_local_experts) || num(cfg.moe_num_experts) || 0);
    const isMoeModel = mc ? Boolean(mc.isMoe) : isMoeConfig(cfg);
    const enableEp = mc ? Boolean(mc.enableEp) : isMoeModel;
    const localExp = nExp ? nExp / Math.max(1, ep) : 0;
    const kvTokens = 131072, kvSeqs = 8;

    const modelObj = (KVC.app && KVC.app.state && KVC.app.state.currentModel) || null;
    const modelName = (modelObj && modelObj.name) || kv.model || "";
    const computeName = (modelObj && modelObj.compute_name) || "";
    const kvSupported = Boolean(KVC.kvIndex && (
      KVC.kvIndex.supports(modelName) || KVC.kvIndex.supports(computeName) || KVC.kvIndex.supports(cfg)
    ));
    const kvDtVal = String(rm.kv_cache_dtype || "auto").toLowerCase();
    const devFam = KVC.device ? KVC.device.normalizeDeviceFamily(kv.device_type || "") : "";
    const isV4Family = Boolean(kv.v4_structural || c.v41_layout);
    const kvB = kvDtVal === "fp8" ? 1
      : (kvDtVal === "bf16" ? 2
        : ((isV4Family && devFam === "A5") ? 1 : 2));
    const liC8 = Boolean(rm.enable_sparse_li_c8) && devFam !== "A5";
    const idxB = liC8 ? 1 : kvB;
    const kvIdx = (kvSupported && KVC.kvIndex)
      ? KVC.kvIndex.compute(cfg, {
        tokens: kvTokens, sequences: zero ? 0 : kvSeqs, tp: Math.max(1, tp),
        kvBytesPerElem: kvB, indexBytesPerElem: idxB,
        deviceFamily: devFam,
        modelName: modelName || computeName,
      })
      : null;
    const kvIndex = kvIdx ? kvIdx.total / GIB : 0;

    const zeroMem = {
      activation: 0, activationBaseBytes: 0, activationMoeBytes: 0,
      hccl: 0, hcclDP: 0, hcclTP: 0, hcclEP: 0, hcclMC2: 0,
      aclgraph: 0, cann: 0, os: 0, graphCount: 0, cannGB: 0,
    };
    const mem = zero ? zeroMem : (mc || (KVC.memModel
      ? KVC.memModel.compute({
        hidden, topk, nExp, dp, tp, ep, mnbts, maxBS, graphCount: 5, cannGB: 1,
        isMoe: isMoeModel, enableEp, deviceType: kv.device_type || "",
      })
      : zeroMem));

    const graphCount = zero ? 0 : (mem.graphCount !== undefined ? mem.graphCount : 5);
    const cannGB = zero ? 0 : (mem.cannGB !== undefined ? mem.cannGB : mem.cann);
    const aclBaseGiB = (KVC.memModel && KVC.memModel.ACLGRAPH_BASE_GIB)
      ? KVC.memModel.ACLGRAPH_BASE_GIB : (0.27 * 1e9 / GIB);
    const activation = zero ? 0 : (num(c.peak_activation_gb) !== null ? num(c.peak_activation_gb) : mem.activation);
    const hccl = mem.hccl;
    const graph = mem.aclgraph;
    const cann = mem.cann;
    const osReserved = zero ? 0 : (num(c.os_reserved_gb) !== null ? num(c.os_reserved_gb) : mem.os);

    const weight = zero ? 0 : (num(c.weight_per_npu_gb) || 0);
    const total = weight + kvIndex + activation + hccl + graph + cann + osReserved;
    const poolBlocks = num(c.num_blocks) || 0;
    const poolBlockSize = num(c.block_size) || 0;
    const maxModelLen = num(kv.max_model_len) || num(c.max_model_len) || 0;
    const poolTokens = poolBlocks * poolBlockSize;
    const pdSingleMax = (!zero && c.pd_concurrency && c.pd_concurrency[activePdTab]
      && c.pd_concurrency[activePdTab].single_max_tokens != null)
      ? c.pd_concurrency[activePdTab].single_max_tokens : null;
    const singleMaxTokens = zero ? 0
      : (pdSingleMax !== null ? pdSingleMax
        : (num(c.single_max_tokens) !== null ? num(c.single_max_tokens)
          : (maxModelLen > 0 ? Math.min(poolTokens, maxModelLen) : poolTokens)));
    const g = (x) => F.fmtGiB(x, 3);
    const pct = deviceHbm ? ((total / deviceHbm) * 100).toFixed(1) : "—";

    {
      const hero = document.getElementById("hero-memory");
      if (hero) {
        const kvMem = zero ? 0 : (Number(c.available_kv_gb) || 0);
        hero.innerHTML =
          `<span class="hero-eyebrow">Estimated KV Cache Memory</span>` +
          `<div class="hero-total"><strong>${F.fmtNum(kvMem, 2)}</strong><span>GiB</span></div>`;
      }
    }

    const gibv = (x) => `${F.fmtNum(x, 3)} GiB`;
    const steps = [];
    if (kvIdx) {
      const st = kvIdx.rows.map((r) =>
        [r.k, r.expr, (r.bytes !== null && r.bytes !== undefined) ? gibv(r.bytes / GIB) : String(r.text)]);
      steps.push({ label: "KV + Index Cache", value: kvIndex, color: "var(--pie-kv)", steps: st });
    }
    {
      const actBase = mem.activationBaseBytes !== undefined ? mem.activationBaseBytes : (2 * 2 * hidden * mnbts);
      const actMoe = mem.activationMoeBytes !== undefined ? mem.activationMoeBytes
        : (topk > 0 ? (enableEp ? 4 * 2 * dp * mnbts * topk / Math.max(1, ep) * hidden : 4 * 2 * mnbts * topk / Math.max(1, tp) * hidden) : 0);
      const actFfn = zero ? 0 : (mem.activationFfnBytes || 0);
      const actVision = zero ? 0 : (mem.activationVisionBytes || 0);
      const st = [["① 基础项",
        `hidden_residual_buffers(2) × activation_dtype_bytes(2 B)`
        + ` × hidden_size(${hidden}) × max_num_batched_tokens(${mnbts})`,
        gibv(actBase / GIB)]];
      if (isMoeModel) {
        st.push(["② MoE 路由项",
          enableEp
            ? `moe_activation_buffers(4) × activation_dtype_bytes(2 B) × DP(${dp})`
              + ` × max_num_batched_tokens(${mnbts}) × top_k(${topk}) ÷ EP(${ep}) × hidden_size(${hidden})`
            : `moe_activation_buffers(4) × activation_dtype_bytes(2 B)`
              + ` × max_num_batched_tokens(${mnbts}) × top_k(${topk}) ÷ TP(${tp}) × hidden_size(${hidden}) (EP=0)`,
          gibv(actMoe / GIB)]);
      } else if (actFfn > 0) {
        const interSz = (mc && mc.intermediateSize) || num(cfg.intermediate_size) || 0;
        st.push(["② Dense FFN 激活项",
          `ffn_swiglu_buffers(2) × activation_dtype_bytes(2 B)`
          + ` × (intermediate_size(${interSz}) ÷ TP(${tp})) × max_num_batched_tokens(${mnbts})`,
          gibv(actFfn / GIB)]);
      }
      if (actVision > 0) {
        const vh = (mc && mc.visionHidden) || 1152;
        const vi = (mc && mc.visionInter) || 4304;
        const vheads = (mc && mc.visionHeads) || 16;
        const vtok = (mc && mc.visionTokens) || 1024;
        const stepIdx = st.length === 1 ? "②" : "③";
        st.push([`${stepIdx} 视觉编码器激活项`,
          `vit_dummy(tokens=${vtok}, hidden=${vh}, inter=${vi}, heads=${vheads} ÷ TP(${tp}))`,
          gibv(actVision / GIB)]);
      }
      steps.push({ label: "peak activation", value: activation, color: "var(--pie-act)", steps: st });
    }
    {
      const dpGiB = zero ? 0 : (mem.hcclDP || 0);
      const tpGiB = zero ? 0 : (mem.hcclTP || 0);
      const epGiB = zero ? 0 : (mem.hcclEP || 0);
      const mc2GiB = zero ? 0 : (mem.hcclMC2 || 0);
      const st = [
        ["① DP buffer",
          dp > 1
            ? `max(⌈(DP(${dp}) + 1) × 4 B ÷ 1 MiB⌉, 50) × 1 MiB`
            : `DP(${dp}) ≤ 1 → 无 DP 通信域`, gibv(dpGiB)],
        ["② TP buffer",
          tp > 1 ? `hccl_tp_buffer(200 MiB)` : `TP(${tp}) ≤ 1 → 无 TP 通信域`, gibv(tpGiB)],
        ["③ EP buffer",
          (isMoeModel && enableEp && ep > 1)
            ? `hccl_ep_buffer(200 MiB)` : `未启用 EP(ep=${ep}) → 0`, gibv(epGiB)],
      ];
      if (isMoeModel) {
        st.push(["④ MC2 buffer",
          (enableEp && ep > 1)
            ? `mc2_buffer_count(2) × (local_experts(${localExp}) × max_num_seqs(${maxBS}) × EP(${ep})`
              + ` × align512(align32(2 B × hidden(${hidden})) + 64)`
              + ` + top_k(${topk}) × max_num_seqs(${maxBS}) × align512(2 B × hidden(${hidden})))`
            : `未启用 EP(ep=${ep}) → 0`,
          gibv(mc2GiB)]);
        st.push(["⑤ 合计", `① + ② + ③ + ④`, gibv(dpGiB + tpGiB + epGiB + mc2GiB)]);
      } else {
        st.push(["④ 合计", `① + ② + ③`, gibv(dpGiB + tpGiB + epGiB)]);
      }
      steps.push({ label: "HCCL buffer", value: hccl, color: "var(--pie-nontorch)", steps: st });
    }
    steps.push({ label: "NPU graph memory", value: graph, color: "var(--pie-os)",
      steps: [["① 图捕获",
        `npu_graph_base_gib(${F.fmtNum(aclBaseGiB, 3)} GiB) ÷ npu_graph_base_graphs(5 张)`
        + ` × npu_graph_count(${graphCount})`,
        gibv(graph)]] });
    steps.push({ label: "CANN + PTA + 算子", value: cann, color: "var(--seq-2)",
      steps: [["① 常量项", `CANN context + PTA + 算子（预估 ${F.fmtNum(cannGB, 2)} GiB）`, gibv(cann)]] });
    steps.push({ label: "Device OS", value: osReserved, color: "var(--pie-device-os, var(--seq-3))",
      steps: [["① 常量项", `Device OS 预留`, gibv(osReserved)]] });

    renderMetrics([["权重占用", weight, "var(--pie-weight)"]]
      .concat(steps.map((d) => [d.label, d.value, d.color]))
      .concat([["可容纳最长token", singleMaxTokens, "var(--seq-3)",
        `${F.fmtTokens(singleMaxTokens)}`, ""]]), total);
    const segs = [
      ["权重", weight, "var(--pie-weight)"],
      ...(kvIdx ? [["KV + Index", kvIndex, "var(--pie-kv)"]] : []),
      ["peak activation", activation, "var(--pie-act)"],
      ["HCCL", hccl, "var(--pie-nontorch)"],
      ["NPU graph", graph, "var(--pie-os)"],
      ["CANN", cann, "var(--seq-2)"],
      ["Device OS", osReserved, "var(--pie-device-os, var(--seq-3))"],
    ].filter((s) => s[1] > 0 && total > 0);
    const stackHtml = `<div class="mem-stack" aria-label="显存构成比例">` +
      segs.map((s) => `<div style="width:${(s[1] / total * 100).toFixed(2)}%;background:${s[2]}" title="${F.escapeAttr(s[0])}: ${F.escapeAttr(g(s[1]))}"></div>`).join("") +
      `</div><div class="mem-legend">` +
      segs.map((s) => `<span><i style="background:${s[2]}"></i>${F.escapeHtml(s[0])} ${F.escapeHtml(g(s[1]))}</span>`).join("") +
      `</div>`;
    const boxHtml = `<div class="mem-details">` + steps.map((d) => {
      const pctD = total > 0 ? (d.value / total * 100).toFixed(1) : "0.0";
      const stepRows = d.steps.map((st) =>
        `<div class="md-step"><span class="md-step-k">${F.escapeHtml(st[0])}</span>` +
        `<code>${F.escapeHtml(st[1])}</code>` +
        `<span class="md-step-v">${F.escapeHtml(st[2])}</span></div>`).join("");
      return `<div class="mem-detail">` +
        `<div class="md-head"><span class="md-label"><i style="background:${d.color}"></i>${F.escapeHtml(d.label)}</span>` +
        `<span class="md-value">${F.fmtNum(d.value, 3)} GiB</span></div>` +
        `<div class="md-pct">${pctD}% of total</div>` +
        stepRows +
        `</div>`;
    }).join("") + `</div>`;
    const mt = document.getElementById("mem-total");
    if (mt) mt.textContent = `${F.fmtNum(total, 3)} GiB · ${pct}%`;
    const wt = document.getElementById("weight-split-total");
    if (wt) wt.textContent = `${F.fmtNum(weight, 3)} GiB`;
    renderConcurrency(kv, c, zero);
    const stackHost = document.getElementById("mem-stack");
    if (stackHost) stackHost.innerHTML = stackHtml;
    host.innerHTML = boxHtml;
  }

  KVC.hostMemory = { render, getActiveTab, setActiveTab };
})(globalThis);
