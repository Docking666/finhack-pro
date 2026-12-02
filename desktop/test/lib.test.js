'use strict';
/**
 * 桌面端纯逻辑测试（node --test，零依赖）。
 *
 * 覆盖三处曾经直接导致"打不开/不可排障"的缺陷：
 *   1. 后端入口解析错误 -> 开发态必闪退
 *   2. 日志不落盘 -> 用户报障无从定位
 *   3. 端口占用即退出 -> 装个别的服务就完全不可用
 */

const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const { resolveBackendCommand, MODULE_ENTRY } = require('../src/lib/backend-entry');
const { createLogWriter } = require('../src/lib/logfile');
const { findAvailablePort } = require('../src/lib/ports');

// ============================================================================
// backend-entry
// ============================================================================

test('模块入口优先于脚本入口', () => {
  const r = resolveBackendCommand({
    isPackaged: false,
    pythonExe: '/usr/bin/python3',
    backendPath: '/app/python',
    exists: (p) => p.includes('standalone.py') || p.endsWith('main.py'),
  });

  assert.strictEqual(r.ok, true);
  assert.strictEqual(r.kind, 'module');
  assert.deepStrictEqual(r.args, ['-u', '-m', MODULE_ENTRY]);
  assert.strictEqual(r.cwd, '/app/python');
  assert.strictEqual(r.env.PYTHONPATH, '/app/python');
});

test('没有模块入口时回退到 main.py 等脚本', () => {
  const r = resolveBackendCommand({
    isPackaged: false,
    pythonExe: 'python',
    backendPath: '/app/python',
    exists: (p) => p.endsWith('app.py'),
  });

  assert.strictEqual(r.kind, 'script');
  assert.deepStrictEqual(r.args, ['-u', path.join('/app/python', 'app.py')]);
});

test('入口都不存在时必须给出可诊断信息，而不是空壳成功', () => {
  const r = resolveBackendCommand({
    isPackaged: false,
    pythonExe: 'python',
    backendPath: '/app/python',
    exists: () => false,
  });

  assert.strictEqual(r.ok, false);
  assert.match(r.reason, /入口未找到/);
  // 必须列出检查过哪些路径，否则用户无法自查
  assert.ok(r.checked.some((p) => p.includes('standalone.py')));
  assert.ok(r.checked.some((p) => p.endsWith('main.py')));
});

test('打包环境直接执行 PyInstaller 产物', () => {
  const exe = '/opt/app/resources/backend/finhack-backend';
  const r = resolveBackendCommand({
    isPackaged: true,
    pythonExe: exe,
    backendPath: '/opt/app/resources/backend',
    exists: (p) => p === exe,
  });

  assert.strictEqual(r.kind, 'pyinstaller');
  assert.deepStrictEqual(r.args, []);
  assert.strictEqual(r.cwd, path.dirname(exe));
});

test('打包环境缺少后端可执行文件 -> 明确失败', () => {
  const r = resolveBackendCommand({
    isPackaged: true,
    pythonExe: '/nope/finhack-backend',
    backendPath: '/nope',
    exists: () => false,
  });

  assert.strictEqual(r.ok, false);
  assert.match(r.reason, /后端可执行文件不存在/);
});

// ============================================================================
// logfile
// ============================================================================

test('日志写入按日期命名并包含标签', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fh-log-'));
  const fixed = new Date('2026-12-03T10:00:00Z');
  const w = createLogWriter({ dir, now: () => fixed });

  w.log('backend', 'hello');
  const file = path.join(dir, 'app-20261203.log');
  const text = fs.readFileSync(file, 'utf8');

  assert.match(text, /\[backend\] hello/);
  assert.strictEqual(w.currentPath(), file);
});

test('多行输出逐行落盘且跳过空行', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fh-log-'));
  const w = createLogWriter({ dir, now: () => new Date('2026-12-03T10:00:00Z') });

  w.block('stderr', 'Traceback:\n\n  File "x.py", line 1\n');

  const text = fs.readFileSync(path.join(dir, 'app-20261203.log'), 'utf8');
  assert.strictEqual(text.trim().split('\n').length, 2);
  assert.match(text, /Traceback/);
});

test('超过大小上限后滚动到新文件，不无限增长', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'fh-log-'));
  const w = createLogWriter({
    dir,
    now: () => new Date('2026-12-03T10:00:00Z'),
    maxBytes: 200,
  });

  for (let i = 0; i < 20; i += 1) w.log('x', 'y'.repeat(30));

  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.log'));
  assert.ok(files.length > 1, '应当发生滚动');
  files.forEach((f) => {
    assert.ok(fs.statSync(path.join(dir, f)).size <= 200 + 128, `${f} 超限`);
  });
});

test('目录不可写时不抛异常（日志问题不能拖垮启动）', () => {
  const w = createLogWriter({ dir: path.join(os.tmpdir(), 'x', '\u0000bad') });
  assert.doesNotThrow(() => w.log('a', 'b'));
});

// ============================================================================
// ports
// ============================================================================

test('首选端口可用时直接使用', async () => {
  const r = await findAvailablePort({
    preferred: 8000,
    isFree: async (p) => p === 8000,
  });
  assert.deepStrictEqual(r, { port: 8000, fallback: false });
});

test('首选端口被占用时顺延而不是失败', async () => {
  const taken = new Set([8000, 8001]);
  const r = await findAvailablePort({
    preferred: 8000,
    range: 10,
    isFree: async (p) => !taken.has(p),
  });
  assert.strictEqual(r.port, 8002);
  assert.strictEqual(r.fallback, true);
});

test('整段端口都被占用时给出原因', async () => {
  const r = await findAvailablePort({
    preferred: 8000,
    range: 2,
    isFree: async () => false,
  });
  assert.strictEqual(r.port, null);
  assert.match(r.reason, /均被占用/);
});

test('非法端口直接拒绝', async () => {
  const r = await findAvailablePort({ preferred: 70000, isFree: async () => true });
  assert.strictEqual(r.port, null);
});

// ============================================================================
// 用真实仓库布局做一次端到端校验（不 mock fs）
// ============================================================================

test('真实仓库布局下解析出模块入口', () => {
  const { resolveBackendCommand: resolveReal } = require('../src/lib/backend-entry');
  const repoPython = path.resolve(__dirname, '..', '..', 'python');

  // 这个断言直接钉住"开发态必闪退"那个 P0：
  // 只要 python/finhack_pro/webui/standalone.py 存在，就必须走 -m，而不是找 main.py
  const r = resolveReal({
    isPackaged: false,
    pythonExe: 'python',
    backendPath: repoPython,
  });

  assert.strictEqual(r.ok, true, r.reason);
  assert.strictEqual(r.kind, 'module');
  assert.deepStrictEqual(r.args, ['-u', '-m', 'finhack_pro.webui.standalone']);
});
