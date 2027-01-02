#!/usr/bin/env bash
# Runs the jobs in queue/ one after another, overnight. New jobs pushed to this branch are picked up between jobs.
#
#   tmux new -s night
#   conda activate sva && cd ~/projects/diver3d-sva && bash scripts/night.sh
#
# - A job is queue/<number>_<name>.sh. It runs once; logs/night/<job>.done or .failed marks it. A failed job does not stop the rest.
# - The code is only updated (git pull) while nothing is training. Waits if somebody is already training.
# - Every 10 minutes the end of each job's log goes to a PRIVATE Hugging Face dataset of the logged-in account
#   (diver3d-lab-logs), so results can be read from elsewhere. Text only: no data, photos or weights. NIGHT_REPORT=0 turns it off.
# - Stop it with Ctrl+C (stops the running job too). Delete a .done / .failed file to run that job again.
set -uo pipefail
set -m                                    # each job gets its own process group, so Ctrl+C can stop all of it
main() {
    cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    local BR N="logs/night" job name rc k
    pid=""
    BR=$(git rev-parse --abbrev-ref HEAD)
    mkdir -p "$N"
    say() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$N/night.txt"; }
    report() { [[ "${NIGHT_REPORT:-1}" == 1 ]] || return 0; python scripts/night_report.py "$N" > "$N/report_error.txt" 2>&1; }
    trap '[[ -n "$pid" ]] && kill -- "-$pid" 2> /dev/null; say "stopped by hand"; exit 130' INT TERM
    say "start on branch $BR"
    if [[ "${NIGHT_REPORT:-1}" == 1 ]]; then
        if report; then say "REPORTING WORKS"; else say "REPORTING FAILED (jobs still run): $(tail -1 "$N/report_error.txt")"; fi
    fi
    while true; do
        k=0
        while pgrep -f 'python (train|test)\.py|queue_[a-z0-9]+\.sh' > /dev/null; do
            (( k++ % 30 == 0 )) && say "waiting: another training is running"
            sleep "${NIGHT_WAIT:-60}"
        done
        git pull -q --ff-only origin "$BR" || say "git pull failed, going on with the code that is here"
        job=""
        for k in queue/[0-9]*.sh; do
            name=$(basename "$k" .sh)
            [[ -e "$k" && ! -e "$N/$name.done" && ! -e "$N/$name.failed" ]] && { job="$k"; break; }
        done
        if [[ -z "$job" ]]; then
            report
            [[ "${NIGHT_ONCE:-0}" == 1 ]] && { say "no more jobs"; return; }
            sleep "${NIGHT_IDLE:-300}"; continue
        fi
        say "JOB $name ($(git rev-parse --short HEAD))"
        bash "$job" > "$N/$name.log" 2>&1 &
        pid=$!
        k=0
        while kill -0 "$pid" 2> /dev/null; do
            sleep "${NIGHT_TICK:-10}"
            (( ++k % 60 == 0 )) && report
        done
        wait "$pid"; rc=$?; pid=""
        if [[ $rc == 0 ]]; then touch "$N/$name.done"; say "DONE $name"; else echo "$rc" > "$N/$name.failed"; say "FAILED $name (exit code $rc)"; fi
        report
    done
}
main "$@"; exit
