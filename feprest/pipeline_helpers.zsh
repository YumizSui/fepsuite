#!/bin/zsh

# Parse the mdrun arguments needed by the retry/error-reporting wrapper.
parse_mdrun_arguments() {
    typeset -ga MDRUN_MULTIDIR
    typeset -g MDRUN_LOG_BASENAME
    MDRUN_MULTIDIR=()
    MDRUN_LOG_BASENAME=""

    local expect_log=0
    local in_multidir=0
    local arg
    for arg in "$@"; do
        if (( expect_log )); then
            MDRUN_LOG_BASENAME=$arg
            expect_log=0
            continue
        fi
        case $arg in
            -deffnm|-l)
                expect_log=1
                in_multidir=0
                ;;
            -multidir)
                in_multidir=1
                ;;
            -*)
                in_multidir=0
                ;;
            *)
                if (( in_multidir )); then
                    MDRUN_MULTIDIR+=($arg)
                fi
                ;;
        esac
    done
    if (( expect_log )); then
        print -u2 "Missing value after -deffnm or -l"
        return 2
    fi
    if [[ $MDRUN_LOG_BASENAME == *.log ]]; then
        MDRUN_LOG_BASENAME=${MDRUN_LOG_BASENAME%.log}
    fi
    if [[ -z $MDRUN_LOG_BASENAME ]]; then
        print -u2 "mdrun requires -deffnm or -l for retry diagnostics"
        return 2
    fi
    if (( ${#MDRUN_MULTIDIR} == 0 )); then
        MDRUN_MULTIDIR=(.)
    fi
}
