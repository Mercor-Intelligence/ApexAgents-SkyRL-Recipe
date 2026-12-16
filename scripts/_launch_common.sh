# Shared helpers for the run_*.sh launch scripts (sourced, not executed).

# When stdout/stderr are redirected to a regular file (the launch log, e.g.
# `bash scripts/run_eval.sh &> eval.log`), make that file owner-only.
restrict_log_mode() {
  local fd
  for fd in 1 2; do
    if [ -f "/dev/fd/$fd" ] && [ -O "/dev/fd/$fd" ]; then
      chmod 600 "/dev/fd/$fd" || true
    fi
  done
}

# Export every variable assigned in the dotenv file $1. xtrace is suspended
# while the file is read so its contents are not echoed, then restored.
load_dotenv() {
  local had_xtrace=0
  case $- in *x*) had_xtrace=1 ;; esac
  { set +x; } 2>/dev/null
  set -a
  source "$1"
  set +a
  if [ "$had_xtrace" = 1 ]; then set -x; fi
}
