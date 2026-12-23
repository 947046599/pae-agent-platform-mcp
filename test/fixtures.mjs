import fsp from "node:fs/promises";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ZipArchive } from "../src/lib/zip.js";

export const MCP_ROOT = fileURLToPath(new URL("../", import.meta.url));
const fixtures = path.join(MCP_ROOT, "test", "fixtures");
const collectionSamples = process.env.PAE_MCP_TEST_FIXTURES_DIR || fixtures;
export const PROFILING_ZIP = path.join(collectionSamples, "dp0_pp0_tp0_dcp0_ep0_rank0_2975203_20260610033559857_ascend_pt.zip");
export const SCHEDULER_FIXTURE_DIR = collectionSamples;
export const HOST_FIXTURE_DIR = collectionSamples;

export async function addHostGroup(root, group, fileName) {
  const dir = await writeManifest(root, group, {
    name: `group-${group}`,
    host: { path: `host/${fileName}`, name: fileName },
  });
  const sourceDir = fileName === "sample.ftrace" ? fixtures : HOST_FIXTURE_DIR;
  await linkOrCopy(path.join(sourceDir, fileName), path.join(dir, "host", fileName));
  return dir;
}

export async function addSchedulerGroup(root, group, { mode = "colocated", withStats = true } = {}) {
  const dir = await writeManifest(root, group, {
    name: `group-${group}`,
    serviceLog: mode === "disagg"
      ? {
        logP: { path: "logs/p.log", name: "P 节点日志" },
        logD: { path: "logs/d.log", name: "D 节点日志" },
        plot: { path: "sched/plot.html", name: "4096_128 请求分布" },
        ...(withStats ? { stats: { path: "sched/aisbench.log", name: "aisbench 实测" } } : {}),
      }
      : {
        log: { path: "logs/service.log", name: "服务化日志" },
        plot: { path: "sched/plot.html", name: "4096_128 请求分布" },
        ...(withStats ? { stats: { path: "sched/aisbench.log", name: "aisbench 实测" } } : {}),
      },
  });
  await linkOrCopy(path.join(SCHEDULER_FIXTURE_DIR, "gsm8kdataset_plot.html"), path.join(dir, "sched", "plot.html"));
  if (withStats) {
    await linkOrCopy(path.join(SCHEDULER_FIXTURE_DIR, "aisbench.log"), path.join(dir, "sched", "aisbench.log"));
  }
  if (mode === "disagg") {
    await linkOrCopy(path.join(SCHEDULER_FIXTURE_DIR, "log2.log"), path.join(dir, "logs", "p.log"));
    await linkOrCopy(path.join(SCHEDULER_FIXTURE_DIR, "log2.log"), path.join(dir, "logs", "d.log"));
  } else {
    await linkOrCopy(path.join(SCHEDULER_FIXTURE_DIR, "log2.log"), path.join(dir, "logs", "service.log"));
  }
  return dir;
}

export async function makeTempRoot() {
  return fsp.mkdtemp(path.join(os.tmpdir(), "pae-mcp-test-"));
}

export async function removeTempRoot(root) {
  await fsp.rm(root, { recursive: true, force: true });
}

export async function linkOrCopy(source, destination) {
  await fsp.mkdir(path.dirname(destination), { recursive: true });
  try {
    await fsp.link(source, destination);
  } catch {
    await fsp.copyFile(source, destination);
  }
}

export async function writeManifest(root, group, manifest) {
  const dir = path.join(root, group);
  await fsp.mkdir(dir, { recursive: true });
  await fsp.writeFile(path.join(dir, "pae-group.json"), JSON.stringify(manifest, null, 2), "utf8");
  return dir;
}

export async function addProfilingZip(root, group, manifestExtra = {}) {
  const dir = await writeManifest(root, group, {
    name: manifestExtra.name || `group-${group}`,
    description: "真实 Profiling fixture 组",
    profiling: { path: "profiling/fixture.zip", name: "fixture-profiling" },
    ...manifestExtra,
  });
  await linkOrCopy(PROFILING_ZIP, path.join(dir, "profiling", "fixture.zip"));
  return dir;
}

const ZIP_RANK_DIR = "dp0_pp0_tp0_dcp0_ep0_rank0_2975203_20260610033559857_ascend_pt";
const MULTI_CARD_INPUTS = ["kernel_details.csv", "api_statistic.csv"];

export async function addMultiCardProfilingDir(root, group) {
  const archive = new ZipArchive(await fsp.readFile(PROFILING_ZIP));
  const manifest = {
    name: `group-${group}`,
    description: "真实 Profiling fixture 的两张卡目录",
    profiling: { path: "profiling", name: "multi-card" },
  };
  const dir = await writeManifest(root, group, manifest);
  for (const card of [0, 1]) {
    const rankDir = ZIP_RANK_DIR.replace("rank0", `rank${card}`);
    const outputDir = path.join(dir, "profiling", rankDir, "ASCEND_PROFILER_OUTPUT");
    await fsp.mkdir(outputDir, { recursive: true });
    for (const name of MULTI_CARD_INPUTS) {
      const data = archive.read(`${ZIP_RANK_DIR}/ASCEND_PROFILER_OUTPUT/${name}`);
      if (!data) throw new Error(`fixture zip 缺少 ${name}`);
      await fsp.writeFile(path.join(outputDir, name), data);
    }
  }
  return dir;
}

export const COMMUNITY_STATE = {
  generatedAt: "2026-10-22T23:00:15.146Z",
  today: { day: "2026-10-23" },
  history: {
    groups: [
      {
        id: "glm-5.2",
        name: "GLM-5.2",
        family: "GLM",
        days: [
          {
            day: "2026-10-23",
            items: [
              {
                kind: "pr", number: 10, title: "[feat] MTP for GLM", titleZh: "GLM 的多 Token 预测",
                url: "https://example/10", mergedAt: "2026-10-23", progressAction: "merged",
              },
              { kind: "issue", number: 3, title: "mtp issue", url: "https://example/i3" },
              {
                kind: "pr", number: 20, title: "[perf] raise throughput", titleZh: "提升吞吐",
                url: "https://example/20", mergedAt: "2026-10-23", progressAction: "merged",
              },
            ],
          },
          {
            day: "2026-09-01",
            items: [
              {
                kind: "pr", number: 1, title: "old mtp", titleZh: "", url: "https://example/1",
                progressAction: "merged", mergedAt: "2026-09-01",
              },
            ],
          },
        ],
      },
      {
        id: "glm51",
        name: "GLM5.1",
        family: "GLM",
        days: [{
          day: "2026-10-22",
          items: [{
            kind: "pr", number: 11, title: "graph mode", titleZh: "图模式",
            url: "https://example/11", progressAction: "open",
          }],
        }],
      },
      {
        id: "qwen3.5",
        name: "Qwen3.5",
        family: "Qwen",
        days: [{
          day: "2026-10-20",
          items: [{
            kind: "pr", number: 12, title: "w8a8 quant", titleZh: "量化",
            url: "https://example/12", mergedAt: "2026-10-20", progressAction: "merged",
          }],
        }],
      },
    ],
  },
};

export function hasAbsolutePath(value) {
  return /[A-Za-z]:\\\\|\/Users\/|\/home\/|C:\\\\|\/tmp\//.test(JSON.stringify(value));
}

export function webLinkCsv(kind) {
  const head = ["Name", "Start Time(us)", "Duration(us)", "Input Shapes"];
  const row = (record) => head.map((name) => record[name] ?? "");
  const rows = [];
  const kernel = (name, start, duration, extra = {}) => rows.push(row({
    Name: name, "Start Time(us)": start, "Duration(us)": duration, ...extra,
  }));
  const addWindow = (pre, duration, odd) => {
    const fused = odd
      ? ["MegaMoeMoeGatingTopKHashFusionOp", "MegaMoeExpertsAiCoreOp"]
      : ["SparseAttentionSparseAttnSoftmaxFusionOp", "QuantMatmulWeightNzOp"];
    kernel("HcPre", pre, 0);
    kernel(fused[0], pre + duration / 2, 10, {
      aic_mac_ratio: odd ? 0.25 : 0.95, aiv_vec_ratio: odd ? 0.8 : 0.15,
    });
    kernel(fused[1], pre + duration * 3 / 4, 10, {
      aic_mac_ratio: odd ? 0.2 : 0.85, aiv_vec_ratio: odd ? 0.85 : 0.1,
    });
    kernel("HcPost", pre + duration, 0);
    return pre + duration;
  };
  const addWindows = (count, first, duration) => {
    let pre = first;
    let last = 0;
    for (let i = 0; i < count; i++) {
      last = addWindow(pre, duration, i % 2 === 1);
      pre += duration + 35;
    }
    return last;
  };
  if (kind === "alpha") {
    kernel("RooflineFillOp", 100, 20);
    kernel("GeScalar_CastAiCore_Cast", 2000, 50);
    const last = addWindows(86, 4000, 4000);
    for (let i = 0; i < 2; i++) kernel("ArgMaxV2AiCore_ArgMaxV2", last + 2000 + i * 30000, 50);
  } else if (kind === "beta0" || kind === "beta1") {
    const count = kind === "beta0" ? 22 : 64;
    let pre = 4000;
    for (let c = 0; c < 3; c++) {
      if (c === 0) kernel("RooflineFillOp", 100, 20);
      else kernel("_compute_slot_mapping_kernel", pre - 200, 20);
      pre = addWindows(count, pre, 4000) + 30000;
    }
  } else {
    throw new Error(`未知的联动合成数据 ${kind}`);
  }
  return `${head.join(",")}\n${rows.map((cells) => cells.join(",")).join("\n")}`;
}

const WEB_LINK_RANK_SUFFIX = "2975203_20260610033559857_ascend_pt";

export async function addWebLinkCsvGroup(root, group, kind, manifestOverrides = {}) {
  const dir = await writeManifest(root, group, {
    name: group,
    description: "web-link 端到端合成组",
    profiling: { path: "profiling", name: group },
    ...manifestOverrides,
  });
  const files = kind === "whole"
    ? [{ pp: 0, csv: webLinkCsv("alpha") }]
    : [{ pp: 0, csv: webLinkCsv("beta0") }, { pp: 1, csv: webLinkCsv("beta1") }];
  for (const { pp, csv } of files) {
    const rankDir = `dp0_pp${pp}_tp0_dcp0_ep0_rank0_${WEB_LINK_RANK_SUFFIX}`;
    const outputDir = path.join(dir, "profiling", rankDir, "ASCEND_PROFILER_OUTPUT");
    await fsp.mkdir(outputDir, { recursive: true });
    await fsp.writeFile(path.join(outputDir, "kernel_details.csv"), csv, "utf8");
  }
  return dir;
}
