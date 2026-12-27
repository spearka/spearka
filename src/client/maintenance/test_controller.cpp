/* SPDX-License-Identifier: Apache-2.0 */
#include "controller.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>

using namespace sp_maintenance;
namespace fs = std::filesystem;

static const std::string old_commit(40, 'a');
static const std::string new_commit(40, 'b');
static const std::string id(64, 'c');

static void require(bool ok, const char *description)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

class FixtureRunner final : public Runner {
public:
    explicit FixtureRunner(const Plan &plan) : p(plan) {}
    Plan p;
    bool running = true, dirty = false, unrelated = false;
    bool stop_seen = false, migrate_seen = false, start_seen = false, merged = false;
    bool fail_build = false, fail_start = false;
    bool run(const std::vector<std::string> &a, std::string *out) override
    {
        if (a[0] == "/usr/bin/git") {
            if (a[1] == "--no-optional-locks") {
                *out = dirty ? " M tracked\n" : "";
                return true;
            }
            if (a[3] == "rev-parse") {
                *out = a[4] == "--show-toplevel" ? a[2] + "\n" :
                    (a[2] == p.candidate || merged ? new_commit : old_commit) + "\n";
                return true;
            }
            if (a[3] == "symbolic-ref") {
                *out = "main\n";
                return true;
            }
            if (a[3] == "merge") {
                merged = true;
                return true;
            }
            return a[3] == "merge-base";
        }
        if (a[0] == "/usr/bin/docker") {
            if (a[1] == "ps") {
                *out = running ? id + "\n" : "";
                if (unrelated)
                    *out += std::string(64, 'd') + "\n";
                return true;
            }
            if (a[1] == "inspect") {
                *out = a.back() + "\ntrue\n" + p.parent + "\n\n" +
                   p.parent + "/spear|/opt/llm/spear\n" +
                   p.parent + "/spear-state|/state\n";
                return true;
            }
            if (a[1] == "exec")
                return a[2] == id && a[3] == "/opt/llm/spear/docker/spearka-connect" &&
                    a[4] == "stop";
            if (a[1] == "stop") {
                stop_seen = true;
                running = false;
                return a.back() == id;
            }
        }
        if (a[0] == "/usr/bin/python3") {
            if (a.back() == "--offline") {
                require(stop_seen, "stop before rename");
                fs::rename(p.parent + "/spear", p.parent + "/spearka");
                fs::create_directory_symlink("spearka", p.parent + "/spear");
                migrate_seen = true;
            }
            return true;
        }
        if (a[0] == "/usr/bin/cmake") {
            if (fail_build)
                return false;
            if (a[1] == "--build") {
                fs::create_directory(a[2] + "/bin");
                std::ofstream(a[2] + "/bin/spearka-chat") << "new";
            }
            return true;
        }
        if (a[0] == "/usr/bin/ctest")
            return true;
        if (a[0] == p.parent + "/spearka/scripts/docker/spearka") {
            require(migrate_seen, "rename before restart");
            if (a.back() == "start") {
                start_seen = true;
                return !fail_start;
            }
            return a.back() == "status" && start_seen;
        }
        return false;
    }
};

static void scenario(bool fail_build, bool fail_start)
{
    char tmp[] = "/tmp/spearka-maintenance-test-XXXXXX";
    require(mkdtemp(tmp) != nullptr, "create fixture");
    Plan p{tmp, std::string(tmp) + "/candidate", id, {new_commit, true}};
    fs::create_directory(p.parent + "/spear");
    fs::create_directory(p.parent + "/spear/bin");
    std::ofstream(p.parent + "/spear/bin/spearka-chat") << "old";
    fs::create_directory(p.candidate);
    FixtureRunner r(p);
    std::string previous, stage;
    require(preflight(p, r, previous) && previous == old_commit, "read-only plan");
    require(!r.stop_seen && !r.migrate_seen, "plan no mutation");
    r.dirty = true;
    require(!preflight(p, r, previous), "dirty refusal");
    r.dirty = false;
    r.unrelated = true;
    require(!preflight(p, r, previous), "overlapping container refusal");
    r.unrelated = false;
    require(preflight(p, r, previous), "clean plan");
    r.fail_build = fail_build;
    r.fail_start = fail_start;
    bool ok = execute(p, r, previous, stage);
    if (fail_build) {
        require(!ok && stage == "prebuild and tests" && !r.stop_seen, "build failure before stop");
    } else {
        require(r.stop_seen && r.migrate_seen && r.start_seen, "full sequence");
        require(fs::is_symlink(p.parent + "/spear"), "compatibility alias");
        require(fs::exists(p.parent + "/spearka/bin/spearka-chat"), "new binary");
        require(fs::exists(p.parent + "/spearka/build-maintenance-previous-aaaaaaaaaaaa/spearka-chat"),
            "preserve old binary");
        require(fail_start ? (!ok && stage == "start bridge and tunnel") :
            (ok && stage == "complete"), "expected finish stage");
    }
    fs::remove_all(tmp);
}

int main()
{
    Request r;
    const Request original{new_commit, true};
    std::string wire = format_request(original);
    require(parse_request(wire, r) && r.commit == new_commit && r.include_data, "protocol");
    require(!parse_request(wire + "command=rm\n", r), "reject arbitrary command");
    require(!parse_request(wire + "\n", r), "reject trailing data");
    require(!parse_request("SPEARKA-MAINTENANCE/2\n", r), "reject version");
    require(format_request({"main", false}).empty(), "reject branch names");
    Plan invalid{"/opt/llm", "/opt/llm/../candidate", id, original};
    require(!validate_plan(invalid), "reject path traversal");
    scenario(false, false);
    scenario(true, false);
    scenario(false, true);
    std::puts("Maintenance controller fixture: OK");
}
