"""Builds a tiny synthetic repo with the Fiddle layout, with known violations and a known import cycle."""
from pathlib import Path

BODY = "\n".join(f"export const v{i} = (x: number) => (x > {i} ? x : {i}) && x || {i};" for i in range(12))

FILES = {
    "packages/app/src/main/a.ts": "import { b } from './b';\nimport { s1 } from '../shared/s1';\n" + BODY,
    "packages/app/src/main/b.ts": "import fs from 'node:fs';\nexport const b = 1;\n" + BODY,
    "packages/app/src/main/a.test.ts": "import { b } from './b';\n" + BODY,
    "packages/app/src/main/index.ts": "export * from './a';\n",
    "packages/app/src/renderer/r.tsx": "import React from 'react';\nimport { b } from '../main/b';\nimport { ipcRenderer } from 'electron';\n" + BODY,
    "packages/app/src/renderer/r2.tsx": "import React from 'react';\nimport { s1 } from '../shared/s1';\n" + BODY,
    "packages/app/src/shared/s1.ts": "import { s2 } from './s2';\nexport const s1 = 1;\n" + BODY,
    "packages/app/src/shared/s2.ts": "import { s1 } from './s1';\nexport const s2 = 2;\n" + BODY,
    "packages/app/src/fiddle/f.ts": "import { app } from 'electron';\nexport const f = 1;\n" + BODY,
    "packages/app/src/ui/u.tsx": "import React from 'react';\n" + BODY,
    "packages/app/src/ipc/i.ts": "import { s1 } from '../shared/s1';\n" + BODY,
    "packages/app/src/preload/p.ts": "import { i } from '../ipc/i';\n" + BODY,
    "packages/core/src/c.ts": "export const c = 1;\n" + BODY,
}


def make_repo(root) -> Path:
    root = Path(root)
    for rel, text in FILES.items():
        p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    return root
