Load-test records, one per measured configuration fingerprint, written by `tests/loadtest.py`.
`start_gpu_services.sh` refuses to start a configuration that has no record here. Records are
machine-specific, so none ship with the repo: run the load test once on your own machine.
