# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import subprocess, sys
for f in ['audit.py','audit_v2.py','audit_v3.py','test_network.py']:
    print('==',f); subprocess.run([sys.executable,f],check=True)
print('run_all ok')
