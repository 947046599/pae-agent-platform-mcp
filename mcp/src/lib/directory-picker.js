import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";

function run(command, args) {
  return new Promise((resolve, reject) => {
    const child = spawn(command, args, {
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
    });
    const stdout = [];
    const stderr = [];
    child.stdout.on("data", (chunk) => stdout.push(chunk));
    child.stderr.on("data", (chunk) => stderr.push(chunk));
    child.once("error", reject);
    child.once("close", (code) => {
      resolve({
        code: code ?? 1,
        stdout: Buffer.concat(stdout).toString("utf8").trim(),
        stderr: Buffer.concat(stderr).toString("utf8").trim(),
      });
    });
  });
}

async function pickWindows() {
  const systemRoot = process.env.SystemRoot || "C:\\Windows";
  const executable = path.join(systemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  const script = [
    "$ErrorActionPreference = 'Stop'",
    "Add-Type -AssemblyName System.Windows.Forms",
    "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)",
    "$dialog = New-Object System.Windows.Forms.FolderBrowserDialog",
    "$dialog.Description = '选择 Profiling 原始目录（仅授权只读引用）'",
    "$dialog.ShowNewFolderButton = $false",
    "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($dialog.SelectedPath) }",
  ].join("; ");
  const result = await run(fs.existsSync(executable) ? executable : "powershell.exe", [
    "-NoProfile", "-STA", "-Command", script,
  ]);
  if (result.code !== 0) throw new Error(result.stderr || "无法打开系统目录选择器");
  return result.stdout || null;
}

async function pickMac() {
  const result = await run("osascript", [
    "-e", 'POSIX path of (choose folder with prompt "选择 Profiling 原始目录（仅授权只读引用）")',
  ]);
  if (result.code === 0) return result.stdout.replace(/\/+$/, "") || null;
  if (/-128/.test(result.stderr)) return null;
  throw new Error(result.stderr || "无法打开系统目录选择器");
}

async function pickLinux() {
  const choices = [
    ["zenity", ["--file-selection", "--directory", "--title=选择 Profiling 原始目录（仅授权只读引用）"]],
    ["kdialog", ["--getexistingdirectory", ".", "--title", "选择 Profiling 原始目录（仅授权只读引用）"]],
  ];
  let lastError = null;
  for (const [command, args] of choices) {
    try {
      const result = await run(command, args);
      if (result.code === 0) return result.stdout || null;
      if (result.code === 1) return null;
      lastError = result.stderr;
    } catch (error) {
      lastError = error.message;
    }
  }
  throw new Error(lastError || "未找到可用的图形目录选择器");
}

export async function pickReferenceDirectory() {
  if (process.platform === "win32") return pickWindows();
  if (process.platform === "darwin") return pickMac();
  return pickLinux();
}
