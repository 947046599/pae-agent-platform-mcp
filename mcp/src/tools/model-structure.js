import { readMemoryPage } from "./memory-calculator.js";
import { readSchedulerPage } from "./scheduler-simulator.js";
import { readWorkloadPage } from "./workload-analyzer.js";
import { readHostPage } from "./host-analyzer.js";
import { renderUsageGuide, USAGE_GUIDE } from "./usage-guide.js";
import {
  ErrorCode, ListResourcesRequestSchema, McpError, ReadResourceRequestSchema,
} from "@modelcontextprotocol/sdk/types.js";
import {
  describeModelStructure, loadModelStructurePage, renderModelStructure, resolveModelStructure,
} from "../lib/model-structure.js";

export async function handleGetModelStructure(args) {
  const page = await loadModelStructurePage();
  const structure = resolveModelStructure(page.models, args.model, args.version);
  const { uri, filename, title, mimeType } = structure;
  const artifact = { uri, name: filename, title, mimeType };
  return {
    ok: true,
    model: structure.model,
    model_id: structure.modelId,
    version: structure.version,
    artifact,
  };
}

function listStructures(page) {
  return Array.from(page.models).flatMap((model) => Array.from(model.versions, (version) =>
    describeModelStructure(model, version),
  ));
}

async function loadResourcePage() {
  try {
    return await loadModelStructurePage();
  } catch (error) {
    throw new McpError(ErrorCode.InternalError, error.message);
  }
}

export async function readRegisteredResource(uri) {
  if (uri === USAGE_GUIDE.uri) {
    return { contents: [{ uri, mimeType: USAGE_GUIDE.mimeType, text: await renderUsageGuide() }] };
  }
  if (uri.startsWith("pae://host/")) {
    const text = await readHostPage(uri);
    if (!text) throw new McpError(ErrorCode.InvalidParams, "Host 分析页不存在或已过期，请重新打开");
    return { contents: [{ uri, mimeType: "text/html", text }] };
  }
  if (uri.startsWith("pae://workload/")) {
    const text = await readWorkloadPage(uri);
    if (!text) throw new McpError(ErrorCode.InvalidParams, "负载分析页不存在或已过期，请重新打开");
    return { contents: [{ uri, mimeType: "text/html", text }] };
  }
  if (uri.startsWith("pae://scheduler/")) {
    const text = await readSchedulerPage(uri);
    if (!text) throw new McpError(ErrorCode.InvalidParams, "调度仿真页不存在或已过期，请重新打开");
    return { contents: [{ uri, mimeType: "text/html", text }] };
  }
  if (uri.startsWith("pae://memory/")) {
    const text = await readMemoryPage(uri);
    if (!text) throw new McpError(ErrorCode.InvalidParams, "显存页不存在或已过期，请重新计算");
    return { contents: [{ uri, mimeType: "text/html", text }] };
  }
  const page = await loadResourcePage();
  const structure = listStructures(page).find((item) => item.uri === uri);
  if (!structure) throw new McpError(ErrorCode.InvalidParams, "未找到模型结构图资源");
  return { contents: [{ uri, mimeType: structure.mimeType, text: renderModelStructure(page, structure) }] };
}

export function registerModelStructureResources(server, externalReader) {
  server.setRequestHandler(ListResourcesRequestSchema, async () => {
    const page = await loadResourcePage();
    const resources = listStructures(page).map(({ uri, filename, title, mimeType }) => ({
      uri, name: filename, title, mimeType,
    }));
    return { resources: [...resources, USAGE_GUIDE] };
  });
  server.setRequestHandler(ReadResourceRequestSchema, async ({ params: { uri } }) => {
    const outside = externalReader ? await externalReader(uri) : null;
    return outside || readRegisteredResource(uri);
  });
}
