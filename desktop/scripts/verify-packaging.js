'use strict';
/**
 * 打包前置校验。
 *
 * 为什么需要：electron-builder.yml 里 `extraResources.from: "build/backend"` 曾指向
 * **不存在的目录**，结果打出来的安装包缺后端 —— 装完点开就是"启动失败"。
 * electron-builder 对缺失的 extraResources 不报错，会静默产出一个坏包。
 * CI 也必须把 PyInstaller 产物复制到 desktop/build/backend/（见 release.yml）。
 *
 * 现在把它变成硬失败：缺什么、该跑哪条命令补，一次说清。
 *
 * 用法：
 *   node scripts/verify-packaging.js          # 手工预检
 *   electron-builder 的 beforePack 钩子自动调用
 */

const fs = require('fs');
const path = require('path');

const DESKTOP_DIR = path.resolve(__dirname, '..');
const BUILD_BACKEND_DIR = path.join(DESKTOP_DIR, 'build', 'backend');

/** 打包必需资源（相对 desktop/） */
function requirements() {
  return [
    {
      path: path.join(BUILD_BACKEND_DIR, 'finhack-backend.exe'),
      alt: [path.join(BUILD_BACKEND_DIR, 'finhack-backend')],
      hint:
        '后端可执行文件缺失。PyInstaller 是 onefile（单个 exe），先构建再复制到 desktop/build/backend/\n' +
        '  cd python && pyinstaller pyinstaller.spec --clean --noconfirm\n' +
        '  mkdir -p ../desktop/build/backend\n' +
        '  cp dist/finhack-backend.exe ../desktop/build/backend/   # macOS 用 finhack-backend',
    },
    {
      path: path.join(DESKTOP_DIR, 'assets', 'icon.png'),
      hint: '应用图标缺失：assets/icon.png（可运行 python assets/make_icons.py 生成占位图标）',
    },
    {
      path: path.join(DESKTOP_DIR, 'assets', 'icon.ico'),
      hint: 'Windows 图标缺失：assets/icon.ico（可运行 python assets/make_icons.py）',
    },
    {
      path: path.join(DESKTOP_DIR, 'src', 'renderer', 'index.html'),
      hint: '加载页缺失：src/renderer/index.html',
    },
    {
      path: path.join(DESKTOP_DIR, 'src', 'preload.js'),
      hint: 'preload 缺失：src/preload.js',
    },
  ];
}

function check() {
  const missing = [];
  for (const req of requirements()) {
    const candidates = [req.path, ...(req.alt || [])];
    const found = candidates.some((p) => fs.existsSync(p));
    if (!found) missing.push(req);
  }
  return missing;
}

function report(missing) {
  if (missing.length === 0) {
    console.log('[verify-packaging] 资源齐全，可以打包');
    return true;
  }
  console.error('[verify-packaging] 打包资源缺失，已中止（不会产出坏安装包）：\n');
  for (const m of missing) {
    console.error(`  ✗ ${m.path}`);
    console.error(`    ${m.hint}\n`);
  }
  return false;
}

/** electron-builder beforePack 钩子 */
module.exports = async function beforePack() {
  const missing = check();
  if (!report(missing)) {
    throw new Error(`打包资源缺失 ${missing.length} 项，见上方提示`);
  }
};

module.exports.check = check;
module.exports.report = report;

if (require.main === module) {
  process.exit(report(check()) ? 0 : 1);
}
