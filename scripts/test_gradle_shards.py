"""Verify Android CI workflow caches/concurrency, CargoAndroidBuild cacheability, and unit-test sharding."""

import math
from pathlib import Path
import re
import tempfile
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


CLIENT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = CLIENT_ROOT.parent
APP_BUILD_GRADLE = CLIENT_ROOT / "app/build.gradle"
TEST_SRC_ROOT = CLIENT_ROOT / "app/src/test/java"
MIRROR_WORKFLOW = CLIENT_ROOT / ".github/workflows/android.yml"
ROOT_WORKFLOW = REPO_ROOT / ".github/workflows/nightjar-android.yml"

TEST_ANNOTATION_RE = re.compile(r"@Test\b")
CONFIG_SDK_RE = re.compile(r"@Config\s*\([^)]*sdk\s*=\s*\{([^}]+)\}")
HEAVY_UI_NAME_RE = re.compile(
    r"(Activity|Game|AppView|PcView|Settings|Overlay|Menu|Shell|Dialog|Navigation|Controller|Recovery)"
)


def load_timing_map(timing_file: Path | None) -> dict[str, int]:
    """Mirror TestShardPlanner.loadTimingMap in client/app/build.gradle."""
    timings: dict[str, int] = {}
    if timing_file is None or not timing_file.is_file():
        return timings
    for raw_line in timing_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        sep = line.find("=")
        if sep <= 0:
            continue
        raw_key = re.sub(r"\.(java|kt|class)$", "", line[:sep].strip()).replace(".", "/")
        raw_val = line[sep + 1 :].strip()
        if not raw_key or not raw_val:
            continue
        try:
            parsed = float(raw_val)
        except ValueError:
            continue
        if math.isfinite(parsed) and parsed > 0.0:
            timings[raw_key] = max(1, int(round(parsed)))
    return timings


def estimate_weight(rel_path: str, file_path: Path, timing_map: dict[str, int]) -> int:
    """Mirror TestShardPlanner.estimateWeight in client/app/build.gradle."""
    timed = timing_map.get(rel_path)
    if timed is not None and timed > 0:
        return timed
    text = file_path.read_text(encoding="utf-8")
    size = file_path.stat().st_size
    test_count = max(1, len(TEST_ANNOTATION_RE.findall(text)))
    is_robolectric = (
        "RobolectricTestRunner" in text
        or "ParameterizedRobolectricTestRunner" in text
        or "Robolectric." in text
        or "@Config(" in text
    )
    if is_robolectric:
        launches_activity = (
            "Robolectric.buildActivity" in text
            or "Robolectric.setupActivity" in text
            or "ActivityScenario" in text
        )
        is_parameterized = "Parameterized" in text
        sdk_mult = 1
        for m in CONFIG_SDK_RE.finditer(text):
            entries = sum(1 for item in m.group(1).split(",") if item.strip())
            if entries > sdk_mult:
                sdk_mult = entries
        weight = 2200 if launches_activity else 1200
        if is_parameterized:
            weight += 800
        weight += (350 if launches_activity else 180) * test_count * sdk_mult
        weight += (size // 32) * sdk_mult
        if HEAVY_UI_NAME_RE.search(file_path.name):
            weight += 400
        return weight
    weight = 100 + 40 * test_count + (size // 128)
    if "RustBridge" in text or "Native" in file_path.name:
        weight += 250
    return weight


def select_shard(
    test_files: dict[str, Path],
    shard_idx: int,
    shard_total: int,
    timing_map: dict[str, int],
) -> list[str]:
    """Mirror TestShardPlanner.selectShard in client/app/build.gradle."""
    weighted = [(rel, estimate_weight(rel, path, timing_map)) for rel, path in test_files.items()]
    weighted.sort(key=lambda item: (-item[1], item[0]))
    loads = [0] * shard_total
    counts = [0] * shard_total
    buckets: list[list[str]] = [[] for _ in range(shard_total)]
    for rel, weight in weighted:
        best = min(range(shard_total), key=lambda s: (loads[s], counts[s], s))
        buckets[best].append(rel)
        loads[best] += weight
        counts[best] += 1
    return sorted(buckets[shard_idx - 1])


def partition_abis(abi_list: list[str], parallelism: int) -> list[list[str]]:
    """Mirror CargoAndroidBuild.partitionAbis in client/app/build.gradle."""
    if not abi_list:
        return []
    group_count = max(1, min(parallelism, len(abi_list)))
    groups: list[list[str]] = [[] for _ in range(group_count)]
    for idx, abi in enumerate(abi_list):
        groups[idx % group_count].append(abi)
    return groups


def _workflow_on(data: dict) -> dict:
    # PyYAML 1.1 parses bare `on:` as boolean True.
    return data.get("on") or data.get(True) or {}


def _find_step(job: dict, step_id: str) -> dict:
    for step in job.get("steps", []):
        if isinstance(step, dict) and step.get("id") == step_id:
            return step
    raise AssertionError(f"step id={step_id!r} not found")


class WorkflowPhase2Tests(unittest.TestCase):
    @unittest.skipUnless(yaml is not None, "PyYAML is required to parse workflow YAML")
    def _assert_split_gradle_caches(self, data: dict, label: str) -> None:
        jobs = data["jobs"]
        build_job = jobs["build"]
        dep_restore = _find_step(build_job, "gradle-cache")
        dep_paths = dep_restore["with"]["path"]
        self.assertIn("~/.gradle/caches/modules-2", dep_paths, label)
        self.assertIn("~/.gradle/wrapper", dep_paths, label)
        self.assertNotIn("build-cache-1", dep_paths, label)

        bc_restore = _find_step(build_job, "gradle-buildcache")
        self.assertEqual(bc_restore["with"]["path"].strip(), "~/.gradle/caches/build-cache-1", label)
        self.assertIn("gradle-buildcache-", bc_restore["with"]["key"], label)
        self.assertIn("${{ github.sha }}", bc_restore["with"]["key"], label)
        self.assertIn("gradle-buildcache-", bc_restore["with"]["restore-keys"], label)

        save_steps = [
            s for s in build_job["steps"]
            if isinstance(s, dict) and str(s.get("uses", "")).startswith("actions/cache/save@")
        ]
        self.assertEqual(len(save_steps), 2, f"{label}: expected separate dependency and build-cache saves")
        bc_save = next(s for s in save_steps if "build-cache-1" in s["with"]["path"])
        self.assertIn("github.ref == 'refs/heads/main'", bc_save["if"], label)
        self.assertIn("steps.gradle-buildcache.outputs.cache-primary-key", bc_save["with"]["key"], label)

        for job_name in ("lint", "unit-tests"):
            job = jobs[job_name]
            job_dep = _find_step(job, "gradle-cache")
            self.assertNotIn("build-cache-1", job_dep["with"]["path"], f"{label}:{job_name}")
            job_bc = _find_step(job, "gradle-buildcache")
            self.assertEqual(job_bc["with"]["path"].strip(), "~/.gradle/caches/build-cache-1", f"{label}:{job_name}")

        for job_name in ("build", "lint", "unit-tests"):
            runs = "\n".join(s.get("run", "") for s in jobs[job_name]["steps"] if isinstance(s, dict))
            self.assertIn("bash scripts/ci-gradle.sh", runs, f"{label}:{job_name} lost 429 retry wrapper")
            self.assertIn("--build-cache", runs, f"{label}:{job_name} should enable --build-cache")

    @unittest.skipUnless(yaml is not None, "PyYAML is required to parse workflow YAML")
    def test_mirror_android_workflow_removes_push_trigger_and_splits_caches(self):
        data = yaml.safe_load(MIRROR_WORKFLOW.read_text(encoding="utf-8"))
        triggers = _workflow_on(data)
        self.assertNotIn("push", triggers)
        self.assertIn("pull_request", triggers)
        self.assertIn("workflow_dispatch", triggers)
        self._assert_split_gradle_caches(data, "client/.github/workflows/android.yml")

    @unittest.skipUnless(yaml is not None, "PyYAML is required to parse workflow YAML")
    def test_root_nightjar_android_workflow_coalesces_main_and_splits_caches(self):
        if not ROOT_WORKFLOW.is_file():
            self.skipTest("Rubylight root workflow absent in standalone mirror checkout")
        data = yaml.safe_load(ROOT_WORKFLOW.read_text(encoding="utf-8"))
        concurrency = data["concurrency"]
        self.assertEqual(concurrency["group"], "nightjar-android-${{ github.ref }}")
        self.assertTrue(concurrency["cancel-in-progress"])
        self._assert_split_gradle_caches(data, ".github/workflows/nightjar-android.yml")


class GradleScriptContractTests(unittest.TestCase):
    def setUp(self):
        self.text = APP_BUILD_GRADLE.read_text(encoding="utf-8")

    def test_preserves_application_id_signing_and_two_jvm_forks(self):
        self.assertIn('applicationId "com.butterpollo.client"', self.text)
        self.assertIn("signingConfigs {", self.text)
        self.assertIn("verifyReleaseSigning", self.text)
        self.assertIn("maxParallelForks = (project.findProperty('unitTestForks') ?: '2') as int", self.text)

    def test_cargo_android_build_cache_inputs_and_parallel_isolation(self):
        cargo_section = self.text[self.text.index("abstract class CargoAndroidBuild") : self.text.index("abstract class CargoHostBuild")]
        self.assertIn("@InputFiles @PathSensitive(PathSensitivity.RELATIVE) @IgnoreEmptyDirectories", cargo_section)
        self.assertIn("@Input\n    abstract Property<String> getNdkVersion()", cargo_section)
        self.assertIn("@Input\n    abstract Property<String> getRustcVersion()", cargo_section)
        self.assertIn("@Input\n    abstract Property<String> getCargoProfile()", cargo_section)
        self.assertIn("@Internal\n    abstract Property<String> getNdkPath()", cargo_section)
        self.assertIn("@Internal\n    abstract Property<Integer> getAbiParallelism()", cargo_section)
        self.assertIn('new File(targetRoot, "abi-group-${groupIdx}")', cargo_section)
        self.assertIn("'--target-dir'", cargo_section)
        self.assertIn("partitionAbis(", cargo_section)
        # Gradle instantiates abstract task classes via generated subclasses (_Decorated),
        # so Groovy closure dispatch inside @TaskAction cannot resolve private superclass methods.
        self.assertIn("    void buildSingleAbi(", cargo_section)
        self.assertNotRegex(cargo_section, r"(?m)^\s*private\s+")

    def test_abi_partitioning_behavior(self):
        all_abis = ["arm64-v8a", "armeabi-v7a", "x86", "x86_64"]
        self.assertEqual(partition_abis(["arm64-v8a"], 2), [["arm64-v8a"]])
        self.assertEqual(partition_abis(all_abis, 1), [all_abis])
        self.assertEqual(partition_abis(all_abis, 2), [["arm64-v8a", "x86"], ["armeabi-v7a", "x86_64"]])
        self.assertEqual(partition_abis(all_abis, 8), [[a] for a in all_abis])
        self.assertEqual(partition_abis([], 2), [])


class TestShardPlannerTests(unittest.TestCase):
    def _discover_repo_tests(self) -> dict[str, Path]:
        result: dict[str, Path] = {}
        for path in sorted(TEST_SRC_ROOT.rglob("*")):
            if path.is_file() and (path.name.endswith("Test.java") or path.name.endswith("Test.kt")):
                rel = re.sub(r"\.(java|kt)$", "", path.relative_to(TEST_SRC_ROOT).as_posix())
                result[rel] = path
        return result

    def test_real_suite_partition_is_complete_disjoint_deterministic_and_balanced(self):
        test_files = self._discover_repo_tests()
        self.assertGreater(len(test_files), 100)

        for total in (1, 2, 3, 4):
            shards = [select_shard(test_files, idx, total, {}) for idx in range(1, total + 1)]
            combined = [item for shard in shards for item in shard]
            self.assertEqual(len(combined), len(test_files), f"shard total={total}")
            self.assertEqual(set(combined), set(test_files.keys()), f"shard total={total}")
            for shard in shards:
                self.assertEqual(shard, sorted(shard))

        # Determinism independent of input dict order.
        reversed_files = dict(reversed(list(test_files.items())))
        self.assertEqual(
            select_shard(test_files, 1, 2, {}),
            select_shard(reversed_files, 1, 2, {}),
        )

        # Balance on 2 shards: weights within 1% and Robolectric count closely balanced.
        s1 = select_shard(test_files, 1, 2, {})
        s2 = select_shard(test_files, 2, 2, {})
        w1 = sum(estimate_weight(r, test_files[r], {}) for r in s1)
        w2 = sum(estimate_weight(r, test_files[r], {}) for r in s2)
        self.assertLess(abs(w1 - w2) / max(w1, w2), 0.01, f"skewed weights: {w1} vs {w2}")

        robo1 = sum(1 for r in s1 if "Robolectric" in test_files[r].read_text(encoding="utf-8"))
        robo2 = sum(1 for r in s2 if "Robolectric" in test_files[r].read_text(encoding="utf-8"))
        # Weight-first LPT interleaves heavy non-Robolectric suites inside the Robolectric weight band,
        # so minor test edits can shift shard parity while total shard weights remain within 1%.
        max_robo_skew = max(12, (robo1 + robo2) // 25)
        self.assertLessEqual(
            abs(robo1 - robo2),
            max_robo_skew,
            f"skewed Robolectric suites: {robo1} vs {robo2} (limit {max_robo_skew})",
        )

    def test_timing_map_overrides_heuristics_and_separates_heavy_adjacent_classes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            files: dict[str, Path] = {}
            for name in ("AHeavyTest", "BHeavyTest", "CLightTest", "DLightTest"):
                p = root / f"{name}.java"
                p.write_text("public class " + name + " { @Test void t() {} }\n", encoding="utf-8")
                files[f"com/limelight/{name}"] = p

            timing_file = root / "test-shard-timings.properties"
            timing_file.write_text(
                "# measured timings in ms\n"
                "com.limelight.AHeavyTest.java = 45000\n"
                "com/limelight/BHeavyTest = 44000\n"
                "com.limelight.CLightTest = 500\n"
                "com/limelight/DLightTest = 400\n"
                "malformed_line_without_equals\n"
                "com.limelight.IgnoredZero = 0\n",
                encoding="utf-8",
            )
            timings = load_timing_map(timing_file)
            self.assertEqual(timings["com/limelight/AHeavyTest"], 45000)
            self.assertEqual(timings["com/limelight/BHeavyTest"], 44000)
            self.assertNotIn("com/limelight/IgnoredZero", timings)

            shard1 = select_shard(files, 1, 2, timings)
            shard2 = select_shard(files, 2, 2, timings)
            # Heavy classes must be placed on opposite shards.
            self.assertNotEqual(
                "com/limelight/AHeavyTest" in shard1,
                "com/limelight/BHeavyTest" in shard1,
            )
            self.assertEqual(set(shard1) | set(shard2), set(files.keys()))
            self.assertEqual(set(shard1) & set(shard2), set())


if __name__ == "__main__":
    unittest.main()
