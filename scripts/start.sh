#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

WEB_PID=""
FINGERING_PID=""
PHYSICS_PID=""
CLEANED_UP=0

APP_MODE="${APP_MODE:-dev}"
FORCE_BUILD="${FORCE_BUILD:-0}"
WEB_HOST="${WEB_HOST:-0.0.0.0}"
WEB_PORT_EXPLICIT=0
if [[ -n "${WEB_PORT:-}" ]]; then
  WEB_PORT_EXPLICIT=1
fi
WEB_PORT="${WEB_PORT:-}"

FINGERING_HOST="${FINGERING_HOST:-127.0.0.1}"
FINGERING_PORT="${FINGERING_PORT:-8765}"
PHYSICS_HOST="${PHYSICS_HOST:-${HAND_PHYSICS_HOST:-127.0.0.1}}"
PHYSICS_PORT="${PHYSICS_PORT:-${HAND_PHYSICS_PORT:-8766}}"
MODEL_DIR="${FINGERING_MODEL_DIR:-$ROOT_DIR/models/local-service}"
FINGERING_CACHE_DIR="${FINGERING_CACHE_DIR:-$ROOT_DIR/uploaded-scores/.fingering-cache}"

FINGERING_PYTHON="${FINGERING_PYTHON:-}"
PHYSICS_PYTHON="${PHYSICS_PYTHON:-}"

ENABLE_FINGERING="${ENABLE_FINGERING:-1}"
ENABLE_PHYSICS="${ENABLE_PHYSICS:-1}"
AUTO_DOWNLOAD_WEIGHTS="${AUTO_DOWNLOAD_WEIGHTS:-1}"
AUTO_PORT="${AUTO_PORT:-0}"
LOG_DIR="${LOG_DIR:-${TMPDIR:-/tmp}/auto-fingering}"
VERBOSE="${VERBOSE:-0}"
CHECK_ONLY=0

log_info() {
  printf '[start] %s\n' "$*"
}

log_warn() {
  printf '[warn] %s\n' "$*" >&2
}

log_err() {
  printf '[error] %s\n' "$*" >&2
}

usage() {
  cat <<'EOF'
用法: ./scripts/start.sh [选项]

一键启动 MusicXML 钢琴自动指法前端（Vite HTTPS）及本地 Python 后端能力：
  1. 前端界面、共享乐谱库与按需指法推理中间件（Vite dev :5173 或 preview :4173，含 /api/scores、/api/fingering）
  2. 高精度指法推理：按需单次子进程运行（server/fingering_service.py --oneshot），推理完成后立即退出，不常驻内存、不占用额外端口，并将推理产物持久化缓存至磁盘
  3. MuJoCo 物理手模服务（services.hand_physics.app.server，默认 :8766，经 /api/physics 代理）

常用选项:
  --mode <dev|preview>        启动模式：dev（开发热更新）或 preview（生产构建预览），默认 dev
  --dev                       等价于 --mode dev
  --preview                   等价于 --mode preview
  --build                     在 preview 模式下强制重新执行 npm run build
  --web-host <host>           前端监听地址（默认 0.0.0.0）
  --web-port <port>           前端端口（dev 默认 5173，preview 默认 4173）
  --fingering-host <host>     兼容参数（按需单次推理模式下不监听独立端口）
  --fingering-port <port>     兼容参数（按需单次推理模式下不监听独立端口）
  --physics-host <host>       物理服务监听地址（默认 127.0.0.1）
  --physics-port <port>       物理服务端口（默认 8766）
  --model-dir <dir>           指法权重目录（默认 models/local-service）
  --fingering-cache-dir <dir> 指法推理磁盘缓存目录（默认 uploaded-scores/.fingering-cache）
  --fingering-python <path>   指定指法推理 Python 解释器路径
  --physics-python <path>     指定物理服务 Python 解释器路径
  --no-fingering              禁用按需高精度指法推理（前端将回退到浏览器内置模型）
  --no-physics                不启动 MuJoCo 物理手模服务
  --frontend-only             仅启动前端（等价于 --no-fingering --no-physics）
  --no-download               缺少权重时不自动从 HuggingFace 下载
  --auto-port                 若默认端口被占用，自动向上顺延可用端口
  --log-dir <dir>             后端日志目录（默认 $TMPDIR/auto-fingering）
  --verbose                   将全部前后端日志直接输出到当前终端
  --check                     仅执行环境与端口预检并输出解析结果，不启动进程
  -h, --help                  显示本帮助信息

常用环境变量:
  APP_MODE, WEB_HOST, WEB_PORT, PHYSICS_HOST, PHYSICS_PORT,
  FINGERING_MODEL_DIR, FINGERING_CACHE_DIR, FINGERING_PYTHON,
  PHYSICS_PYTHON, ENABLE_FINGERING, ENABLE_PHYSICS,
  AUTO_DOWNLOAD_WEIGHTS, AUTO_PORT, LOG_DIR, VERBOSE

示例:
  ./scripts/start.sh
  ./scripts/start.sh --mode preview
  ./scripts/start.sh --auto-port
  ./scripts/start.sh --no-physics
  ./scripts/start.sh --check --web-port 15173 --fingering-port 18765 --physics-port 18766
EOF
}

require_arg() {
  if [[ "$1" -lt 2 ]]; then
    log_err "选项 $2 需要一个参数值。运行 --help 查看用法。"
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      require_arg $# "$1"
      APP_MODE="$2"
      shift 2
      ;;
    --mode=*)
      APP_MODE="${1#*=}"
      shift
      ;;
    --dev)
      APP_MODE="dev"
      shift
      ;;
    --preview)
      APP_MODE="preview"
      shift
      ;;
    --build)
      FORCE_BUILD=1
      shift
      ;;
    --web-host)
      require_arg $# "$1"
      WEB_HOST="$2"
      shift 2
      ;;
    --web-host=*)
      WEB_HOST="${1#*=}"
      shift
      ;;
    --web-port)
      require_arg $# "$1"
      WEB_PORT="$2"
      WEB_PORT_EXPLICIT=1
      shift 2
      ;;
    --web-port=*)
      WEB_PORT="${1#*=}"
      WEB_PORT_EXPLICIT=1
      shift
      ;;
    --fingering-host)
      require_arg $# "$1"
      FINGERING_HOST="$2"
      shift 2
      ;;
    --fingering-host=*)
      FINGERING_HOST="${1#*=}"
      shift
      ;;
    --fingering-port)
      require_arg $# "$1"
      FINGERING_PORT="$2"
      shift 2
      ;;
    --fingering-port=*)
      FINGERING_PORT="${1#*=}"
      shift
      ;;
    --physics-host)
      require_arg $# "$1"
      PHYSICS_HOST="$2"
      shift 2
      ;;
    --physics-host=*)
      PHYSICS_HOST="${1#*=}"
      shift
      ;;
    --physics-port)
      require_arg $# "$1"
      PHYSICS_PORT="$2"
      shift 2
      ;;
    --physics-port=*)
      PHYSICS_PORT="${1#*=}"
      shift
      ;;
    --model-dir)
      require_arg $# "$1"
      MODEL_DIR="$2"
      shift 2
      ;;
    --model-dir=*)
      MODEL_DIR="${1#*=}"
      shift
      ;;
    --fingering-cache-dir)
      require_arg $# "$1"
      FINGERING_CACHE_DIR="$2"
      shift 2
      ;;
    --fingering-cache-dir=*)
      FINGERING_CACHE_DIR="${1#*=}"
      shift
      ;;
    --fingering-python)
      require_arg $# "$1"
      FINGERING_PYTHON="$2"
      shift 2
      ;;
    --fingering-python=*)
      FINGERING_PYTHON="${1#*=}"
      shift
      ;;
    --physics-python)
      require_arg $# "$1"
      PHYSICS_PYTHON="$2"
      shift 2
      ;;
    --physics-python=*)
      PHYSICS_PYTHON="${1#*=}"
      shift
      ;;
    --no-fingering)
      ENABLE_FINGERING=0
      shift
      ;;
    --no-physics)
      ENABLE_PHYSICS=0
      shift
      ;;
    --frontend-only)
      ENABLE_FINGERING=0
      ENABLE_PHYSICS=0
      shift
      ;;
    --no-download)
      AUTO_DOWNLOAD_WEIGHTS=0
      shift
      ;;
    --auto-port)
      AUTO_PORT=1
      shift
      ;;
    --log-dir)
      require_arg $# "$1"
      LOG_DIR="$2"
      shift 2
      ;;
    --log-dir=*)
      LOG_DIR="${1#*=}"
      shift
      ;;
    --verbose)
      VERBOSE=1
      shift
      ;;
    --check)
      CHECK_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      log_err "未知参数: $1（运行 ./scripts/start.sh --help 查看全部选项）"
      exit 2
      ;;
  esac
done

if [[ "$APP_MODE" != "dev" && "$APP_MODE" != "preview" ]]; then
  log_err "无效的 --mode: '$APP_MODE'（仅支持 dev 或 preview）"
  exit 2
fi

if [[ "$WEB_PORT_EXPLICIT" -eq 0 ]]; then
  if [[ "$APP_MODE" == "preview" ]]; then
    WEB_PORT=4173
  else
    WEB_PORT=5173
  fi
fi

validate_port() {
  local name="$1"
  local val="$2"
  if ! [[ "$val" =~ ^[0-9]+$ ]] || [[ "$val" -lt 1 || "$val" -gt 65535 ]]; then
    log_err "无效的 $name 端口: '$val'（必须为 1-65535 的整数）"
    exit 2
  fi
}

validate_port "--web-port" "$WEB_PORT"
validate_port "--fingering-port" "$FINGERING_PORT"
validate_port "--physics-port" "$PHYSICS_PORT"

probe_host() {
  case "$1" in
    ""|0.0.0.0|::|"[::]") printf '127.0.0.1' ;;
    *) printf '%s' "$1" ;;
  esac
}

resolve_executable() {
  local cand="$1"
  if [[ -z "$cand" ]]; then
    return 1
  fi
  if [[ "$cand" == */* ]]; then
    if [[ -x "$cand" ]]; then
      printf '%s' "$cand"
      return 0
    fi
    return 1
  fi
  command -v "$cand" 2>/dev/null
}

python_has_modules() {
  local py="$1"
  local imports="$2"
  "$py" -c "import $imports" >/dev/null 2>&1
}

python_has_fingering_runtime() {
  local py="$1"
  "$py" -c "import importlib.util as u, sys; np=u.find_spec('numpy') is not None; ort=u.find_spec('onnxruntime') is not None; th=u.find_spec('torch') is not None; sys.exit(0 if (np and (ort or th)) else 1)" >/dev/null 2>&1
}

python_has_onnxruntime() {
  local py="$1"
  "$py" -c "import importlib.util as u, sys; sys.exit(0 if (u.find_spec('numpy') is not None and u.find_spec('onnxruntime') is not None) else 1)" >/dev/null 2>&1
}

is_port_free() {
  local host="$1"
  local port="$2"
  node -e '
const net = require("node:net");
const host = process.argv[1];
const port = Number(process.argv[2]);
const probeHost = (!host || host === "0.0.0.0" || host === "::" || host === "[::]") ? "127.0.0.1" : host;
let settled = false;
const done = (code) => {
  if (settled) return;
  settled = true;
  process.exit(code);
};
const sock = net.createConnection({ host: probeHost, port });
sock.setTimeout(300);
sock.once("connect", () => { sock.destroy(); done(1); });
sock.once("timeout", () => { sock.destroy(); done(1); });
sock.once("error", () => {
  sock.destroy();
  try {
    const srv = net.createServer();
    srv.unref();
    srv.once("error", () => done(1));
    srv.listen({ host, port, exclusive: true }, () => {
      srv.close(() => done(0));
    });
  } catch {
    done(1);
  }
});
' "$host" "$port" >/dev/null 2>&1
}

port_in_reserved() {
  local port="$1"
  case "$RESERVED_PORTS" in
    *" $port "*) return 0 ;;
    *) return 1 ;;
  esac
}

reserve_port() {
  RESERVED_PORTS="${RESERVED_PORTS}$1 "
}

cleanup() {
  local exit_code=$?
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - EXIT INT TERM

  local pid
  local any_alive=0
  for pid in "$WEB_PID" "$FINGERING_PID" "$PHYSICS_PID"; do
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
      any_alive=1
    fi
  done

  if [[ "$any_alive" -eq 1 ]]; then
    local i=0
    while [[ "$i" -lt 25 ]]; do
      local still_running=0
      for pid in "$WEB_PID" "$FINGERING_PID" "$PHYSICS_PID"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
          still_running=1
          break
        fi
      done
      if [[ "$still_running" -eq 0 ]]; then
        break
      fi
      sleep 0.2
      i=$((i + 1))
    done

    for pid in "$WEB_PID" "$FINGERING_PID" "$PHYSICS_PID"; do
      if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        kill -KILL "$pid" 2>/dev/null || true
      fi
    done
  fi

  for pid in "$WEB_PID" "$FINGERING_PID" "$PHYSICS_PID"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done

  exit "$exit_code"
}

dump_log_tail() {
  local title="$1"
  local logfile="$2"
  if [[ -f "$logfile" ]]; then
    log_err "---- $title 最近日志 ($logfile) ----"
    tail -n 40 "$logfile" >&2 || true
    log_err "----------------------------------------"
  fi
}

wait_fingering_ready() {
  local url="$1"
  local pid="$2"
  local logfile="$3"
  local i=0
  while [[ "$i" -lt 120 ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log_err "指法推理服务启动后意外退出。"
      dump_log_tail "指法推理服务" "$logfile"
      return 1
    fi
    local info=""
    if info="$(node -e '
const url = process.argv[1];
(async () => {
  const res = await fetch(url, { signal: AbortSignal.timeout(1500) });
  if (!res.ok) process.exit(1);
  const data = await res.json();
  if (!data || data.ok !== true) process.exit(1);
  process.stdout.write(`${data.device || ""}|${data.models ?? ""}`);
})().catch(() => process.exit(1));
' "$url" 2>/dev/null)"; then
      FINGERING_DEVICE="${info%%|*}"
      FINGERING_MODELS="${info#*|}"
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  log_err "指法推理服务在 60 秒内未就绪 ($url)。"
  dump_log_tail "指法推理服务" "$logfile"
  return 1
}

wait_physics_ready() {
  local url="$1"
  local pid="$2"
  local logfile="$3"
  local i=0
  while [[ "$i" -lt 90 ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log_err "MuJoCo 物理服务启动后意外退出。"
      dump_log_tail "MuJoCo 物理服务" "$logfile"
      return 1
    fi
    local info=""
    if info="$(node -e '
const url = process.argv[1];
(async () => {
  const res = await fetch(url, { signal: AbortSignal.timeout(1500) });
  if (!res.ok) process.exit(1);
  const data = await res.json();
  if (!data || data.status !== "ok" || data.modelLoaded !== true) process.exit(1);
  process.stdout.write(`${data.mujocoVersion || ""}|${data.handModel || ""}`);
})().catch(() => process.exit(1));
' "$url" 2>/dev/null)"; then
      PHYSICS_MUJOCO_VER="${info%%|*}"
      PHYSICS_HAND_MODEL="${info#*|}"
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  log_err "MuJoCo 物理服务在 45 秒内未就绪 ($url)。"
  dump_log_tail "MuJoCo 物理服务" "$logfile"
  return 1
}

wait_web_ready() {
  local url="$1"
  local pid="$2"
  local logfile="$3"
  local i=0
  while [[ "$i" -lt 40 ]]; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log_err "Vite 前端服务启动后意外退出。"
      dump_log_tail "Vite 前端服务" "$logfile"
      return 1
    fi
    if node -e '
const https = require("node:https");
const req = https.get(process.argv[1], { rejectUnauthorized: false, timeout: 1500 }, (res) => {
  res.resume();
  process.exit(res.statusCode && res.statusCode < 500 ? 0 : 1);
});
req.on("timeout", () => { req.destroy(); process.exit(1); });
req.on("error", () => process.exit(1));
' "$url" 2>/dev/null; then
      return 0
    fi
    sleep 0.5
    i=$((i + 1))
  done
  log_err "Vite 前端服务在 20 秒内未就绪 ($url)。"
  dump_log_tail "Vite 前端服务" "$logfile"
  return 1
}

detect_lan_ip() {
  node -e '
const os = require("node:os");
const ifs = os.networkInterfaces();
for (const name of Object.keys(ifs)) {
  for (const addr of ifs[name] || []) {
    if (addr && addr.family === "IPv4" && !addr.internal) {
      process.stdout.write(addr.address);
      process.exit(0);
    }
  }
}
' 2>/dev/null || true
}

# ==============================================================================
# 1. 环境预检
# ==============================================================================

PREFLIGHT_ERRORS=0
HAS_NODE=0

if command -v node >/dev/null 2>&1; then
  HAS_NODE=1
  NODE_VER="$(node -p 'process.versions.node' 2>/dev/null || true)"
  if ! node -e 'const [maj,min]=process.versions.node.split(".").map(Number); if (maj<22 || (maj===22 && min<12)) process.exit(1);' 2>/dev/null; then
    log_err "Node.js 版本过低（当前 ${NODE_VER:-未知}），需要 >= 22.12.0。"
    PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
  fi
else
  log_err "未找到 node，请先安装 Node.js >= 22.12.0。"
  PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
fi

if ! command -v npm >/dev/null 2>&1; then
  log_err "未找到 npm，请先安装 Node.js 与 npm。"
  PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
fi

if [[ ! -x "$ROOT_DIR/node_modules/.bin/vite" ]]; then
  log_err "未找到前端依赖（缺少 node_modules/.bin/vite），请先运行: npm install"
  PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
fi

if [[ ! -f "$ROOT_DIR/.certs/key.pem" || ! -f "$ROOT_DIR/.certs/cert.pem" ]]; then
  if ! command -v openssl >/dev/null 2>&1; then
    log_err "缺少本地 HTTPS 证书 (.certs/) 且未找到 openssl，请安装 openssl 后重试。"
    PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
  fi
fi

# 探测指法推理 Python（按需单次运行仅需 onnxruntime+numpy 或 torch+numpy，无需常驻 uvicorn）
if [[ "$ENABLE_FINGERING" -eq 1 ]]; then
  RESOLVED_FINGERING_PY=""
  if [[ -n "$FINGERING_PYTHON" ]]; then
    if RESOLVED_FINGERING_PY="$(resolve_executable "$FINGERING_PYTHON")"; then
      if ! python_has_fingering_runtime "$RESOLVED_FINGERING_PY"; then
        log_err "指定的 --fingering-python ($RESOLVED_FINGERING_PY) 缺少依赖（需要 onnxruntime+numpy 或 torch+numpy）。"
        log_err "  轻量推理安装: $RESOLVED_FINGERING_PY -m pip install -r server/requirements-service-lite.txt"
        log_err "  完整安装:     $RESOLVED_FINGERING_PY -m pip install -r server/requirements-service.txt"
        RESOLVED_FINGERING_PY=""
        PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
      fi
    else
      log_err "指定的 --fingering-python 不存在或不可执行: $FINGERING_PYTHON"
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  else
    FINGERING_CANDIDATES=(
      "$ROOT_DIR/.venv-fingering/bin/python3"
      "$ROOT_DIR/.venv-fingering/bin/python"
      "$ROOT_DIR/.venv/bin/python3"
      "$ROOT_DIR/.venv/bin/python"
      "$ROOT_DIR/.venv-physics/bin/python3"
      "$ROOT_DIR/.venv-physics/bin/python"
    )
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
      FINGERING_CANDIDATES+=("$VIRTUAL_ENV/bin/python3" "$VIRTUAL_ENV/bin/python")
    fi
    FINGERING_CANDIDATES+=("python3" "python3.12" "python3.11" "python")

    FALLBACK_TORCH_PY=""
    for raw_cand in "${FINGERING_CANDIDATES[@]}"; do
      if cand="$(resolve_executable "$raw_cand")" && python_has_fingering_runtime "$cand"; then
        if python_has_onnxruntime "$cand"; then
          RESOLVED_FINGERING_PY="$cand"
          break
        elif [[ -z "$FALLBACK_TORCH_PY" ]]; then
          FALLBACK_TORCH_PY="$cand"
        fi
      fi
    done
    if [[ -z "$RESOLVED_FINGERING_PY" && -n "$FALLBACK_TORCH_PY" ]]; then
      RESOLVED_FINGERING_PY="$FALLBACK_TORCH_PY"
    fi

    if [[ -z "$RESOLVED_FINGERING_PY" ]]; then
      log_err "未找到包含指法推理依赖（onnxruntime+numpy 或 torch+numpy）的 Python 环境。"
      log_err "  推荐轻量安装（Mac mini / CPU，仅需 ~30MB，无需 PyTorch）:"
      log_err "    python3 -m venv .venv-fingering && .venv-fingering/bin/pip install -r server/requirements-service-lite.txt"
      log_err "  或完整安装（含 PyTorch 回退与 ONNX 导出能力）:"
      log_err "    python3 -m venv .venv-fingering && .venv-fingering/bin/pip install -r server/requirements-service.txt"
      log_err "  如果暂不需要高精度指法推理，可加参数: --no-fingering"
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  fi
  FINGERING_PYTHON="$RESOLVED_FINGERING_PY"
fi

# 探测 MuJoCo 物理服务 Python
if [[ "$ENABLE_PHYSICS" -eq 1 ]]; then
  RESOLVED_PHYSICS_PY=""
  if [[ -n "$PHYSICS_PYTHON" ]]; then
    if RESOLVED_PHYSICS_PY="$(resolve_executable "$PHYSICS_PYTHON")"; then
      if ! python_has_modules "$RESOLVED_PHYSICS_PY" "mujoco, numpy, scipy, osqp, fastapi, uvicorn, pydantic"; then
        log_err "指定的 --physics-python ($RESOLVED_PHYSICS_PY) 缺少依赖（需要 mujoco, numpy, scipy, osqp, fastapi, uvicorn, pydantic）。"
        log_err "  请运行: $RESOLVED_PHYSICS_PY -m pip install -r services/hand_physics/requirements.txt"
        RESOLVED_PHYSICS_PY=""
        PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
      fi
    else
      log_err "指定的 --physics-python 不存在或不可执行: $PHYSICS_PYTHON"
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  else
    PHYSICS_CANDIDATES=(
      "$ROOT_DIR/.venv-physics/bin/python3"
      "$ROOT_DIR/.venv-physics/bin/python"
      "$ROOT_DIR/.venv/bin/python3"
      "$ROOT_DIR/.venv/bin/python"
    )
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
      PHYSICS_CANDIDATES+=("$VIRTUAL_ENV/bin/python3" "$VIRTUAL_ENV/bin/python")
    fi
    PHYSICS_CANDIDATES+=("python3.12" "python3.11" "python3" "python")

    for raw_cand in "${PHYSICS_CANDIDATES[@]}"; do
      if cand="$(resolve_executable "$raw_cand")" && python_has_modules "$cand" "mujoco, numpy, scipy, osqp, fastapi, uvicorn, pydantic"; then
        RESOLVED_PHYSICS_PY="$cand"
        break
      fi
    done

    if [[ -z "$RESOLVED_PHYSICS_PY" ]]; then
      log_err "未找到包含 MuJoCo 物理服务依赖（mujoco, numpy, scipy, osqp, fastapi, uvicorn, pydantic）的 Python 环境（需 Python >=3.11,<3.13）。"
      log_err "  请运行:"
      log_err "    python3.12 -m venv .venv-physics && .venv-physics/bin/pip install -r services/hand_physics/requirements.txt"
      log_err "  如果暂不需要 3D 物理手模，可加参数: --no-physics"
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  fi
  PHYSICS_PYTHON="$RESOLVED_PHYSICS_PY"
fi

# 检查模型权重状态
WEIGHTS_STATUS="跳过（未启用指法服务）"
if [[ "$ENABLE_FINGERING" -eq 1 ]]; then
  if [[ -f "$MODEL_DIR/onnx/manifest.json" ]]; then
    WEIGHTS_STATUS="已就绪 ONNX 轻量包 ($MODEL_DIR/onnx/manifest.json)"
  elif [[ -f "$MODEL_DIR/manifest.json" ]]; then
    WEIGHTS_STATUS="已就绪 ($MODEL_DIR/manifest.json)"
  elif [[ "$AUTO_DOWNLOAD_WEIGHTS" -eq 0 ]]; then
    log_err "缺少指法模型权重 ($MODEL_DIR/manifest.json)，且已设置 --no-download。"
    log_err "  请手动下载: ${FINGERING_PYTHON:-python3} scripts/fingering/download_weights.py --target-dir \"$MODEL_DIR\""
    WEIGHTS_STATUS="缺失"
    PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
  else
    if [[ "${FINGERING_WEIGHTS_SOURCE:-auto}" == "huggingface" && -n "$FINGERING_PYTHON" ]] && ! python_has_modules "$FINGERING_PYTHON" "huggingface_hub"; then
      log_err "缺少模型权重 ($MODEL_DIR/manifest.json)，且指定了 HuggingFace 源但 $FINGERING_PYTHON 未安装 huggingface_hub。"
      log_err "  请运行: $FINGERING_PYTHON -m pip install huggingface_hub"
      WEIGHTS_STATUS="缺失（无法自动下载）"
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    else
      WEIGHTS_STATUS="缺失（启动时将自动从 GitHub Release 下载 ONNX 轻量包到 $MODEL_DIR/onnx）"
    fi
  fi
fi

# 端口可用性检查与两阶段 --auto-port 解析
RESERVED_PORTS=" "
WEB_RESOLVED=0
FINGERING_RESOLVED=0
PHYSICS_RESOLVED=0

if [[ "$HAS_NODE" -eq 1 ]]; then
  # Pass 1: 优先保留各自配置且空闲的端口
  if ! port_in_reserved "$WEB_PORT" && is_port_free "$WEB_HOST" "$WEB_PORT"; then
    reserve_port "$WEB_PORT"
    WEB_RESOLVED=1
  fi

  # 指法推理以按需单次子进程方式运行，不监听独立端口
  FINGERING_RESOLVED=1

  if [[ "$ENABLE_PHYSICS" -eq 1 ]]; then
    if ! port_in_reserved "$PHYSICS_PORT" && is_port_free "$PHYSICS_HOST" "$PHYSICS_PORT"; then
      reserve_port "$PHYSICS_PORT"
      PHYSICS_RESOLVED=1
    fi
  else
    PHYSICS_RESOLVED=1
  fi

  # Pass 2: 解决冲突或已占用的端口
  RESOLVED_PORT=""
  resolve_busy_port() {
    local label="$1"
    local host="$2"
    local orig_port="$3"
    local flag_hint="$4"
    RESOLVED_PORT=""

    if [[ "$AUTO_PORT" -eq 1 ]]; then
      local cand=$((orig_port + 1))
      local limit=$((orig_port + 100))
      if [[ "$limit" -gt 65535 ]]; then
        limit=65535
      fi
      while [[ "$cand" -le "$limit" ]]; do
        if ! port_in_reserved "$cand" && is_port_free "$host" "$cand"; then
          reserve_port "$cand"
          log_warn "$label 端口 $orig_port 已被占用或冲突，自动改用端口 $cand"
          RESOLVED_PORT="$cand"
          return 0
        fi
        cand=$((cand + 1))
      done
      log_err "$label 端口 $orig_port 已被占用，且在 $orig_port-$limit 范围内未找到可用端口。"
      return 1
    else
      log_err "$label 端口 $orig_port 已被占用（或与其他服务冲突）。请使用 $flag_hint <端口> 指定空闲端口，或加上 --auto-port 自动选择。"
      return 1
    fi
  }

  if [[ "$WEB_RESOLVED" -eq 0 ]]; then
    if resolve_busy_port "前端 Vite" "$WEB_HOST" "$WEB_PORT" "--web-port"; then
      WEB_PORT="$RESOLVED_PORT"
      WEB_RESOLVED=1
    else
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  fi

  if [[ "$FINGERING_RESOLVED" -eq 0 ]]; then
    if resolve_busy_port "指法推理服务" "$FINGERING_HOST" "$FINGERING_PORT" "--fingering-port"; then
      FINGERING_PORT="$RESOLVED_PORT"
      FINGERING_RESOLVED=1
    else
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  fi

  if [[ "$PHYSICS_RESOLVED" -eq 0 ]]; then
    if resolve_busy_port "MuJoCo 物理服务" "$PHYSICS_HOST" "$PHYSICS_PORT" "--physics-port"; then
      PHYSICS_PORT="$RESOLVED_PORT"
      PHYSICS_RESOLVED=1
    else
      PREFLIGHT_ERRORS=$((PREFLIGHT_ERRORS + 1))
    fi
  fi
fi

if [[ "$CHECK_ONLY" -eq 1 ]]; then
  echo "================ 环境预检摘要 ================"
  echo "运行模式        : $APP_MODE"
  echo "前端监听        : https://${WEB_HOST}:${WEB_PORT}"
  if [[ "$ENABLE_FINGERING" -eq 1 ]]; then
    echo "指法推理模式    : 按需单次子进程（不常驻服务，不占用独立端口）"
    echo "指法 Python     : ${FINGERING_PYTHON:-未找到}"
    echo "指法模型权重    : $WEIGHTS_STATUS"
    echo "指法磁盘缓存    : $FINGERING_CACHE_DIR"
  else
    echo "指法推理模式    : 未启用 (--no-fingering)"
  fi
  if [[ "$ENABLE_PHYSICS" -eq 1 ]]; then
    echo "MuJoCo 物理服务 : 启用 (http://${PHYSICS_HOST}:${PHYSICS_PORT})"
    echo "物理 Python     : ${PHYSICS_PYTHON:-未找到}"
  else
    echo "MuJoCo 物理服务 : 未启用 (--no-physics)"
  fi
  echo "日志目录        : $LOG_DIR"
  echo "=============================================="
  if [[ "$PREFLIGHT_ERRORS" -gt 0 ]]; then
    log_err "预检发现 $PREFLIGHT_ERRORS 个问题，请按上方提示修复。"
    exit 1
  fi
  log_info "预检通过。"
  exit 0
fi

if [[ "$PREFLIGHT_ERRORS" -gt 0 ]]; then
  log_err "环境预检未通过（共 $PREFLIGHT_ERRORS 项），启动已中止。"
  exit 1
fi

# ==============================================================================
# 2. 模型权重下载 & 生产构建（启动子进程前完成）
# ==============================================================================

if [[ "$ENABLE_FINGERING" -eq 1 && ! -f "$MODEL_DIR/manifest.json" && ! -f "$MODEL_DIR/onnx/manifest.json" ]]; then
  log_info "未检测到指法权重 ($MODEL_DIR)，正在从 GitHub Release 下载 ONNX 轻量权重包..."
  "$FINGERING_PYTHON" "$ROOT_DIR/scripts/fingering/download_weights.py" --target-dir "$MODEL_DIR"
fi

if [[ "$APP_MODE" == "preview" ]]; then
  if [[ "$FORCE_BUILD" -eq 1 || ! -f "$ROOT_DIR/dist/index.html" ]]; then
    log_info "正在构建前端生产产物 (npm run build)..."
    npm run build
  fi
fi

# ==============================================================================
# 3. 启动所有服务并管理生命周期
# ==============================================================================

mkdir -p "$LOG_DIR"
FINGERING_LOG="$LOG_DIR/fingering.log"
PHYSICS_LOG="$LOG_DIR/physics.log"
WEB_LOG="$LOG_DIR/web.log"

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

FINGERING_PROBE_HOST="$(probe_host "$FINGERING_HOST")"
PHYSICS_PROBE_HOST="$(probe_host "$PHYSICS_HOST")"
WEB_PROBE_HOST="$(probe_host "$WEB_HOST")"

FINGERING_DEVICE=""
FINGERING_MODELS=""
PHYSICS_MUJOCO_VER=""
PHYSICS_HAND_MODEL=""

if [[ "$ENABLE_FINGERING" -eq 1 ]]; then
  export FINGERING_ENABLED=1
  export FINGERING_PYTHON="$FINGERING_PYTHON"
  export FINGERING_MODEL_DIR="$MODEL_DIR"
  export FINGERING_CACHE_DIR="$FINGERING_CACHE_DIR"
else
  export FINGERING_ENABLED=0
fi

if [[ "$ENABLE_PHYSICS" -eq 1 ]]; then
  log_info "正在启动 MuJoCo 物理服务 (${PHYSICS_HOST}:${PHYSICS_PORT})..."
  if [[ "$VERBOSE" -eq 1 ]]; then
    MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
    OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" \
      "$PHYSICS_PYTHON" -m uvicorn services.hand_physics.app.server:app \
      --host "$PHYSICS_HOST" --port "$PHYSICS_PORT" --log-level info &
  else
    MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" \
    OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}" \
      "$PHYSICS_PYTHON" -m uvicorn services.hand_physics.app.server:app \
      --host "$PHYSICS_HOST" --port "$PHYSICS_PORT" --log-level info \
      >"$PHYSICS_LOG" 2>&1 &
  fi
  PHYSICS_PID=$!
fi

if [[ "$ENABLE_PHYSICS" -eq 1 ]]; then
  wait_physics_ready "http://${PHYSICS_PROBE_HOST}:${PHYSICS_PORT}/api/physics/health" "$PHYSICS_PID" "$PHYSICS_LOG"
  export PHYSICS_BACKEND_URL="http://${PHYSICS_PROBE_HOST}:${PHYSICS_PORT}"
fi

log_info "正在启动前端 Vite ($APP_MODE 模式, ${WEB_HOST}:${WEB_PORT})..."
if [[ "$APP_MODE" == "preview" ]]; then
  if [[ "$VERBOSE" -eq 1 ]]; then
    "$ROOT_DIR/node_modules/.bin/vite" preview --host "$WEB_HOST" --port "$WEB_PORT" --strictPort &
  else
    "$ROOT_DIR/node_modules/.bin/vite" preview --host "$WEB_HOST" --port "$WEB_PORT" --strictPort \
      >"$WEB_LOG" 2>&1 &
  fi
else
  if [[ "$VERBOSE" -eq 1 ]]; then
    "$ROOT_DIR/node_modules/.bin/vite" --host "$WEB_HOST" --port "$WEB_PORT" --strictPort &
  else
    "$ROOT_DIR/node_modules/.bin/vite" --host "$WEB_HOST" --port "$WEB_PORT" --strictPort \
      >"$WEB_LOG" 2>&1 &
  fi
fi
WEB_PID=$!

wait_web_ready "https://${WEB_PROBE_HOST}:${WEB_PORT}/" "$WEB_PID" "$WEB_LOG"

LAN_IP=""
if [[ "$WEB_HOST" == "0.0.0.0" || "$WEB_HOST" == "::" || "$WEB_HOST" == "[::]" ]]; then
  LAN_IP="$(detect_lan_ip)"
fi

echo ""
echo "=============================================================="
echo "  MusicXML 钢琴自动指法全栈服务已就绪 ($APP_MODE 模式)"
echo "=============================================================="
echo "  本地访问地址 : https://localhost:${WEB_PORT}"
if [[ -n "$LAN_IP" ]]; then
  echo "  局域网地址   : https://${LAN_IP}:${WEB_PORT}"
fi
if [[ "$VERBOSE" -eq 0 ]]; then
  echo "  前端日志     : $WEB_LOG"
fi
echo "--------------------------------------------------------------"
if [[ "$ENABLE_FINGERING" -eq 1 ]]; then
  echo "  指法推理后端 : 按需单次推理（不常驻进程，推理后立即释放内存）"
  echo "    路由与缓存 : /api/fingering  (缓存目录: ${FINGERING_CACHE_DIR})"
else
  echo "  指法推理后端 : 未启用（前端将使用内置指法模型）"
fi
if [[ "$ENABLE_PHYSICS" -eq 1 ]]; then
  echo "  MuJoCo 物理  : 已就绪  http://${PHYSICS_PROBE_HOST}:${PHYSICS_PORT}"
  echo "    代理路由   : /api/physics    (MuJoCo: ${PHYSICS_MUJOCO_VER:-未知}, 手型: ${PHYSICS_HAND_MODEL:-M})"
  if [[ "$VERBOSE" -eq 0 ]]; then
    echo "    日志文件   : $PHYSICS_LOG"
  fi
else
  echo "  MuJoCo 物理  : 未启用（键盘仅显示目标键位与指号提示）"
fi
echo "--------------------------------------------------------------"
echo "  提示: 首次打开自签名 HTTPS 页面需信任证书以启用 Web MIDI。"
echo "  按 Ctrl+C 可一键停止所有前后端服务。"
echo "=============================================================="
echo ""

set +e
wait "$WEB_PID"
WEB_EXIT=$?
set -e
exit "$WEB_EXIT"
