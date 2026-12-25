from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from tomato_core.storage import PlatformStore


_VAR_RE = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


class PromptRegistry:
    """
    Immutable versioned prompt registry with mutable aliases ('prod', 'staging').
    Promoting a version updates one alias pointer and invalidates the in-memory cache
    immediately—zero deploys required.
    """

    def __init__(self, store: PlatformStore) -> None:
        self.store = store
        self._cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        self._prompts_version: int = store.get_state_version("prompts")

    def create_version(
        self,
        team_id: str,
        slug: str,
        template: str,
        variables: Optional[List[str]] = None,
        alias: Optional[str] = None,
    ) -> Dict[str, Any]:
        detected_vars = sorted(set(_VAR_RE.findall(template)))
        vars_list = sorted(set(variables or []) | set(detected_vars))
        sha = hashlib.sha256(template.encode("utf-8")).hexdigest()
        now = time.time()

        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT prompt_id FROM prompts WHERE team_id = ? AND slug = ?",
                (team_id, slug),
            ).fetchone()
            if row:
                prompt_id = row["prompt_id"]
            else:
                prompt_id = f"prm_{uuid.uuid4().hex[:10]}"
                self.store._conn.execute(
                    "INSERT INTO prompts (prompt_id, team_id, slug, created_at) VALUES (?, ?, ?, ?)",
                    (prompt_id, team_id, slug, now),
                )

            max_row = self.store._conn.execute(
                "SELECT COALESCE(MAX(version_num), 0) AS mx FROM prompt_versions WHERE prompt_id = ?",
                (prompt_id,),
            ).fetchone()
            next_version = int(max_row["mx"]) + 1
            version_id = f"prv_{uuid.uuid4().hex[:10]}"
            self.store._conn.execute(
                """
                INSERT INTO prompt_versions (version_id, prompt_id, version_num, template, variables_json, sha256, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (version_id, prompt_id, next_version, template, json.dumps(vars_list), sha, now),
            )
            if alias:
                self.store._conn.execute(
                    """
                    INSERT INTO prompt_aliases (prompt_id, alias, version_num, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(prompt_id, alias) DO UPDATE SET version_num = excluded.version_num, updated_at = excluded.updated_at
                    """,
                    (prompt_id, alias, next_version, now),
                )
                self._cache.pop((team_id, slug, alias), None)
            self.store._conn.commit()
        if alias:
            self._prompts_version = self.store.bump_state_version("prompts")
            self.store.bump_state_version(f"cache:{team_id}")

        return {
            "prompt_id": prompt_id,
            "team_id": team_id,
            "slug": slug,
            "version": next_version,
            "variables": vars_list,
            "sha256": sha,
            "alias": alias,
        }

    def promote(self, team_id: str, slug: str, version: int, alias: str = "prod") -> Dict[str, Any]:
        now = time.time()
        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT prompt_id FROM prompts WHERE team_id = ? AND slug = ?",
                (team_id, slug),
            ).fetchone()
            if not row:
                raise KeyError(f"Prompt '{slug}' not found for team '{team_id}'")
            prompt_id = row["prompt_id"]
            vrow = self.store._conn.execute(
                "SELECT version_num FROM prompt_versions WHERE prompt_id = ? AND version_num = ?",
                (prompt_id, version),
            ).fetchone()
            if not vrow:
                raise KeyError(f"Version v{version} not found for prompt '{slug}'")
            self.store._conn.execute(
                """
                INSERT INTO prompt_aliases (prompt_id, alias, version_num, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(prompt_id, alias) DO UPDATE SET version_num = excluded.version_num, updated_at = excluded.updated_at
                """,
                (prompt_id, alias, version, now),
            )
            self.store._conn.commit()
        # Instant hot-reload cache invalidation (local + cross-process via state_versions)
        self._cache.pop((team_id, slug, alias), None)
        self._prompts_version = self.store.bump_state_version("prompts")
        self.store.bump_state_version(f"cache:{team_id}")
        return {"team_id": team_id, "slug": slug, "alias": alias, "version": version, "promoted_at": now}

    def resolve(self, team_id: str, prompt_ref: str) -> Dict[str, Any]:
        """
        Resolves 'slug@prod' or 'slug@v2' or 'slug' (defaults to @prod).
        """
        if "@" in prompt_ref:
            slug, target = prompt_ref.split("@", 1)
        else:
            slug, target = prompt_ref, "prod"

        # Cross-process hot-reload: invalidate in-memory cache if control plane bumped version
        cur_ver = self.store.get_state_version("prompts")
        if cur_ver != self._prompts_version:
            self._cache.clear()
            self._prompts_version = cur_ver

        cache_key = (team_id, slug, target)
        if cache_key in self._cache:
            return self._cache[cache_key]

        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT prompt_id FROM prompts WHERE team_id = ? AND slug = ?",
                (team_id, slug),
            ).fetchone()
            if not row:
                raise KeyError(f"Prompt '{slug}' not found")
            prompt_id = row["prompt_id"]

            if target.startswith("v") and target[1:].isdigit():
                vnum = int(target[1:])
            elif target.isdigit():
                vnum = int(target)
            else:
                arow = self.store._conn.execute(
                    "SELECT version_num FROM prompt_aliases WHERE prompt_id = ? AND alias = ?",
                    (prompt_id, target),
                ).fetchone()
                if not arow:
                    raise KeyError(f"Alias '{target}' not set for prompt '{slug}'")
                vnum = int(arow["version_num"])

            vrow = self.store._conn.execute(
                "SELECT * FROM prompt_versions WHERE prompt_id = ? AND version_num = ?",
                (prompt_id, vnum),
            ).fetchone()
            if not vrow:
                raise KeyError(f"Version v{vnum} not found for prompt '{slug}'")

        resolved = {
            "prompt_id": prompt_id,
            "slug": slug,
            "version": int(vrow["version_num"]),
            "template": vrow["template"],
            "variables": json.loads(vrow["variables_json"] or "[]"),
            "sha256": vrow["sha256"],
        }
        self._cache[cache_key] = resolved
        return resolved

    @staticmethod
    def render(template: str, variables: Optional[Dict[str, Any]] = None) -> str:
        vars_map = variables or {}
        return _VAR_RE.sub(lambda m: str(vars_map.get(m.group(1), m.group(0))), template)

    def list_prompts(self, team_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.store._lock:
            if team_id:
                prows = self.store._conn.execute(
                    "SELECT * FROM prompts WHERE team_id = ? ORDER BY created_at DESC", (team_id,)
                ).fetchall()
            else:
                prows = self.store._conn.execute("SELECT * FROM prompts ORDER BY created_at DESC").fetchall()
            result = []
            for p in prows:
                pid = p["prompt_id"]
                versions = [
                    {
                        "version": int(v["version_num"]),
                        "template": v["template"],
                        "variables": json.loads(v["variables_json"] or "[]"),
                        "sha256": v["sha256"],
                    }
                    for v in self.store._conn.execute(
                        "SELECT * FROM prompt_versions WHERE prompt_id = ? ORDER BY version_num ASC", (pid,)
                    ).fetchall()
                ]
                aliases = {
                    a["alias"]: int(a["version_num"])
                    for a in self.store._conn.execute(
                        "SELECT alias, version_num FROM prompt_aliases WHERE prompt_id = ?", (pid,)
                    ).fetchall()
                }
                result.append(
                    {
                        "prompt_id": pid,
                        "team_id": p["team_id"],
                        "slug": p["slug"],
                        "aliases": aliases,
                        "versions": versions,
                    }
                )
            return result
