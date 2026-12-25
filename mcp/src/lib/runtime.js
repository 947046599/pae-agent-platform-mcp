import { fileURLToPath } from "node:url";

export const RUNTIME_ROOT = fileURLToPath(new URL("../../runtime/", import.meta.url));
