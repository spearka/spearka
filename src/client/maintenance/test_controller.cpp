/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
#include "controller.h"
#include <client/maintenance/inbox.h>
#include <client/maintenance/turn_gate.h>
#include "test_former_parser.h"
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace sp_maintenance;
namespace fs = std::filesystem;

static const std::string old_commit(40, 'a');
static const std::string new_commit(40, 'b');
static const std::string id(64, 'c');
static const std::string other_id(64, 'd');
static const std::string session_id(64, 'e');

/**
 * @brief Ends the test when a condition does not hold.
 *
 * @param ok           The condition.
 * @param description  What was expected.
 */

static void require(bool ok, const std::string &description)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description.c_str());
        std::exit(1);
    }
}

struct Killed {};

// How the machine is laid out: the names before the migration, the present
// ones with a candidate worktree, or the commit on a branch of the checkout.

enum Layout { FORMER, RENAMED, IN_PLACE };

// The machine: directories are real, what git, docker and the launcher would
// do to it is simulated. "fail" makes one command fail, "kill" ends the
// controller right after one.

class Machine final : public Runner {
public:
    Plan p;
    bool running = true, restarted = false, dirty = false;

    // Whether showing the notice of the stop was tried, even in vain.

    bool noticed = false;
    std::string label, head = old_commit, fail, kill;
    std::string mounts, other_mounts, other_label;

    // The other container ends between its listing and its inspection.

    bool vanish = false;
    int containers_started = 0;
    std::map<std::string, std::string> images{{"spearka:1-project", "old"},
                                              {"spearka:1-project-content", "content"}};
    int suspended = 0, resumed = 0, resumed_rolled_back = 0, bases_built = 0;

    // The host: its processes, the lock its bridge holds, and what starting
    // that bridge was asked. "seize" gives the lock to a stranger once the
    // checkout is built; "session" is a container the bridge drives.

    std::string proc, run_dir;
    int lock = -1, host_attempts = 0;
    bool host_up = false, seize = false, session = false, supported = true;
    bool session_ready = true, session_lost_on_first_restart = false;
    int session_probes = 0;
    std::vector<std::string> host_started;

	// A session of the bridge works, which only the bridge tells; the image of
	// the containers takes the lock of the turns.

	bool active = false, gated = true;

	/**
	 * @brief Tells whether a turn that would begin now is refused.
	 *
	 * @return true while the controller keeps new turns out.
	 */

	bool frozen() const
	{
		bool busy = false;
		int gate = turn_gate_take(state(), false, busy);

		turn_gate_release(gate);

		return busy;
	}

    /**
     * @brief Gives the process file system of the fixture.
     *
     * @return Its path.
     */

    std::string processes() const override { return proc; }

    /**
     * @brief Gives the state directory.
     *
     * @return Its path.
     */

    std::string state() const { return p.parent + "/spear-state"; }

    /**
     * @brief Writes a process of the host.
     *
     * @param pid    Its identifier.
     * @param args   Its command line.
     * @param space  Its PID namespace; the controller's is "pid:[1]".
     */

    void process(const std::string &pid, const std::vector<std::string> &args,
                 const std::string &space = "pid:[1]")
    {
        fs::remove_all(proc + "/" + pid);
        fs::create_directories(proc + "/" + pid + "/ns");
        fs::create_symlink(space, proc + "/" + pid + "/ns/pid");
        std::ofstream out(proc + "/" + pid + "/cmdline", std::ios::binary);
        for (const auto &arg : args)
            out << arg << '\0';
    }

    /**
     * @brief Gives the command line spearka-connect starts a bridge with.
     *
     * @param given  The options that depend on the operator.
     * @return The command line.
     */

    std::vector<std::string> bridge_line(const std::vector<std::string> &given) const
    {
        std::vector<std::string> args{"flock", "-n", "-E", "75", state() + "/connect/bridge.lock",
            "/cache/app/bin/spearka-chat", "bridge", "serve", "--host", "127.0.0.1", "--port", "8765",
            "--state-dir", state(), "--launcher", checkout() + "/docker/spearka-chat-container"};
        args.insert(args.end(), given.begin(), given.end());
        return args;
    }

    /**
     * @brief Takes the lock of the bridge.
     *
     * @return true when it was free.
     */

    bool take_lock()
    {
        lock = open((state() + "/connect/bridge.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (lock >= 0 && flock(lock, LOCK_EX | LOCK_NB) == 0)
            return true;
        close(lock);
        lock = -1;
        return false;
    }

    /**
     * @brief Runs a bridge on the host, with its record.
     *
     * @param given  The options that depend on the operator.
     * @param watch  Whether the watcher of the tunnel runs.
     */

    void host_bridge(const std::vector<std::string> &given, bool watch)
    {
        require(take_lock(), "one bridge at a time");
        process("100", bridge_line(given));
        if (watch)
            process("101", {"flock", "-n", "-E", "75", state() + "/connect/supervise.lock", "bash",
                            "spearka-connect", "supervise"});
        std::ofstream(run_dir + "/bridge.pid") << "100\n";
        host_up = true;
    }

    /**
     * @brief Ends the bridge of the host, and leaves a session it drove.
     */

    void host_down()
    {
        if (!host_up)
            return;
        close(lock);
        lock = -1;
        for (const char *name : {"/100", "/101"})
            fs::remove_all(proc + name);
        fs::remove(run_dir + "/bridge.pid");
        host_up = false;
    }

    /**
     * @brief Simulates a command, or its failure, or the end of the controller after it.
     *
     * @param a    The command.
     * @param out  Receives its output.
     * @return true when it succeeds.
     */

    bool run(const std::vector<std::string> &a, std::string *out) override
    {
        std::string line;
        for (const auto &arg : a)
            line += (line.empty() ? "" : " ") + arg;

        // The former version starts whatever happens to the new one.

        const bool former = a[0] == "/usr/bin/env" && head == old_commit;
        if (line.find("source/docker/spearka-connect start") != std::string::npos)
            host_attempts++;
        if (line.find("/proc/1/fd/1") != std::string::npos) {
            require(a[1] == "exec" && ((running && a[2] == id) ||
                (!other_mounts.empty() && a[2] == other_id)) &&
                line.find("SPEARKA: The Maintenance Controller") != std::string::npos,
                "the notice goes to the container while it runs");
            noticed = true;
        }
        if (!former && !fail.empty() && line.find(fail) != std::string::npos)
            return false;
        bool ok = act(a, line, out);
        if (kill == "RESTART" ? former && restarted :
            !kill.empty() && line.find(kill) != std::string::npos) {
            kill.clear();
            throw Killed{};
        }
        return ok;
    }

private:
    /**
     * @brief Gives where the checkout is now.
     *
     * @return Its path, under either name.
     */

    std::string checkout() const
    {
        return fs::is_directory(p.parent + "/spearka") ? p.parent + "/spearka" : p.parent + "/spear";
    }

    /**
     * @brief Does what spearka-connect does on the host.
     *
     * @param a  The command.
     * @return true when it succeeds.
     */

    bool connect_on_host(const std::vector<std::string> &a)
    {
        require(a[1] == "SPEARKA_SOURCE=" + checkout() && a[2] == "SPEARKA_STATE_DIR=" + state() &&
            a[3] == "SPEARKA_CONNECT_RUN=" + run_dir &&
            a[4] == "SPEARKA_LAUNCH_ROOT=" + p.parent + "/candidate", "on the directories of the bridge");
        if (a[6] == "stop") {
            require(frozen(), "no turn can begin under the bridge that is stopped");
            host_down();
            return true;
        }
        if (a[6] == "status")
            return host_up;
        if (host_up)
            return true;
        if (lock >= 0)
            return false;

        std::vector<std::string> given;
        for (size_t i = 7; i < a.size(); ++i) {
            if (a[i] == "--ask" || a[i] == "--auto")
                given.push_back("--spearka-arg=" + a[i]);
            else if (a[i].find('=') != std::string::npos)
                given.push_back(a[i]);
        }
        given.push_back("--root=" + a[4].substr(a[4].find('=') + 1));
        given.push_back("--root=" + checkout());
        host_started.assign(a.begin() + 7, a.end());
        host_bridge(given, a.back() == "--net-watch");
        return true;
    }

    /**
     * @brief Does to the fixture what a command would do to a machine.
     *
     * @param a     The command.
     * @param line  The same, as one line.
     * @param out   Receives its output.
     * @return true when it succeeds.
     */

    bool act(const std::vector<std::string> &a, const std::string &line, std::string *out)
    {
        auto has = [&](const char *word) { return line.find(word) != std::string::npos; };
        if (a[0] == "/usr/bin/timeout") {
            require(a.size() == 10 && a[3].ends_with("/spearka-session") &&
                a[4] == "--socket" && a[5] == p.host.session && a.back() == "true",
                "bounded real host session probe");
            session_probes++;
            return session_ready && !(session_lost_on_first_restart && host_attempts == 1);
        }
        if (a[0] == "/usr/bin/git") {
            if (a[1] == "--no-optional-locks") {
                *out = dirty ? " M tracked\n" : "";
                return true;
            }
            if (a[1] == "clone")
                return fs::create_directory(a.back());
            const bool main = a[2] == checkout();
            if (has("cat-file"))
                return supported;
            if (has("--show-toplevel"))
                *out = a[2] + "\n";
            else if (has("rev-parse HEAD"))
                *out = (main ? head : new_commit) + "\n";
            else if (has("symbolic-ref"))
                *out = p.branch + "\n";
            else if (has("merge --ff-only") || has("reset --keep") || has("switch --quiet --detach"))
                head = a.back();
            return true;
        }
        if (a[0] == "/usr/bin/docker") {
            require(a[1] != "stop" || frozen(), "no turn can begin in what is stopped");
            if (has("grep -q turns.lock"))
                return gated;
            if (a[1] == "image" && a[2] == "ls") {
                const auto found = images.find(a.back().substr(std::string("reference=").size()));
                *out = found == images.end() ? "" : found->second + "\n";
            } else if (a[1] == "image") {
                require(a[3] == "--no-prune", "only the name goes");
                images.erase(a.back());
            } else if (a[1] == "tag") {
                require(images.count(a[2]) == 1, "tag an image that exists");
                images[a[3]] = images[a[2]];
            } else if (a[1] == "ps") {
                *out = running ? id + "\n" : "";
                if (!other_mounts.empty())
                    *out += other_id + "\n";
                if (session)
                    *out += session_id + "\n";
            } else if (a[1] == "inspect" && a.back() == session_id) {
                *out = session_id + "\ntrue\n\n\nabc\n" + checkout() + "|/opt/llm/spearka\n" + state() +
                    "|/state\n";
            } else if (a[1] == "inspect" && a.back() == other_id && vanish) {
                other_mounts.clear();
                return false;
            } else if (a[1] == "inspect") {
                *out = a.back() + "\ntrue\n" + (a.back() == id ? label : other_label) + "\n\n\n" +
                    (a.back() == id ? mounts : other_mounts);
            } else if (a[1] == "stop" && a.back() == session_id) {
                require(!host_up, "a session is stopped after its bridge");
                session = false;
            } else if (a[1] == "stop" && a.back() == other_id) {
                require(noticed && !p.others.empty(), "another container is planned and told");
                noticed = false;
                other_mounts.clear();
            } else if (a[1] == "stop") {
                require(a.back() == id, "only a known container is stopped");
                require(noticed, "the terminal is told before the stop");
                require(p.others.empty() || other_mounts.empty(), "the one to start again stops last");
                running = false;
            } else if (has("/proc/1/fd/1")) {
                return true;
            } else {
                require(!p.host.on(), "a bridge of the host is not stopped from a container");
                return line == "/usr/bin/docker exec " + id +
                    " /opt/llm/spear/docker/spearka-connect stop";
            }
            return true;
        }
        if (a[0] == "/usr/bin/python3") {
            require(a[1] == p.work + "/source/scripts/rename-checkouts.py", "script from the copy");
            const std::string old = p.parent + "/spear", now = p.parent + "/spearka";
            if (has("--apply") && !fs::is_symlink(old)) {
                require(!running && !restarted, "stopped before the rename");
                fs::rename(old, now);
                fs::create_directory_symlink("spearka", old);
            }
            if (has("--rollback")) {
                require(!restarted, "stopped before the names go back");
                fs::remove(old);
                fs::rename(now, old);
            }
            return true;
        }
        if (a[0] == p.work + "/source/scripts/docker/build-tiered.sh") {
            require(running || p.container.empty(), "the image is built before anything stops");
            require(images[a[3] + "-content"] == "content", "laid on the content");
            images[a[3]] = "new";
            return true;
        }
        if (a[0] == "/usr/bin/cmake") {
            if (a[1] == "--build") {
                fs::create_directory(a[2] + "/bin");
                std::ofstream(a[2] + "/bin/spearka-chat") << "new";
                if (seize && a[2] != p.work + "/build")
                    seize = !take_lock();
            }
            return true;
        }
        if (a[0] == "/usr/bin/ctest")
            return true;
        if (a[0] == p.work + "/build/bin/spearka-chat") {
            if (has("suspend")) {
                if (active) {
                    *out = "active session abc is not idle\n";
                    return false;
                }
                if (has("--check"))
                    return true;
                require(running || host_up, "suspended while it runs");
                require(frozen(), "no turn can begin once the sessions are recorded");
                std::ofstream(p.work + "/sessions.json") << "{}";
                suspended++;
            } else if (has("--rolled-back")) {
                require(!frozen(), "sessions that go back may work");
                resumed_rolled_back++;
            } else {
                require(!frozen(), "resumed sessions may work");
                require(restarted || host_up, "resumed on the new version");
                resumed++;
            }
            return true;
        }
        if (a[0] == "/usr/bin/env" && has("build-tiered.sh base")) {
            require(running || p.container.empty(), "the base is built before anything stops");
            require(a[1] == "SPEARKA_BIN_DIR=" + p.work + "/build/bin" &&
                fs::exists(p.work + "/build/bin/spearka-chat"), "with the programs of the prebuild");
            require(a[2] == p.work + "/source/scripts/docker/build-tiered.sh", "script from the copy");
            require(a[4] == "--base-corpora", "the corpora come from the policy");
            bases_built++;
            images[a[9]] = "new-base";
            images[a[9] + "-content"] = "new-base-content";
            return true;
        }
        if (a[0] == "/usr/bin/env" && a.size() > 6 && a[5] == p.work + "/source/docker/spearka-connect")
            return connect_on_host(a);
        if (a[0] == "/usr/bin/env") {
            require(a[1] == "SPEARKA_SOURCE=" + checkout() &&
                a[2] == p.work + "/source/scripts/docker/spearka", "launcher of the copy, on the checkout");
            if (has("--stop"))
                restarted = false;
            else if (has("start") && lock >= 0)
                return false;
            else if (has("start") || has("--attach true")) {
                containers_started += !restarted;
                restarted = true;
            }
            return true;
        }
        return false;
    }
};

/**
 * @brief Reads a file.
 *
 * @param path  The file.
 * @return Its content; "" when there is none.
 */

static std::string text_of(const std::string &path)
{
    std::ifstream in(path);
    std::string text;
    std::getline(in, text, '\0');
    return text;
}

struct Fixture {
    std::string top;
    Machine m;
    Journal j;

    /**
     * @brief Makes a machine that runs the former version.
     *
     * @param layout  How it is laid out.
     */

    explicit Fixture(Layout layout = FORMER)
    {
        const bool renamed = layout != FORMER;
        char tmp[] = "/tmp/spearka-maintenance-test-XXXXXX";
        require(mkdtemp(tmp) != nullptr, "create fixture");
        top = fs::canonical(tmp);
        const std::string parent = top + "/llm";
        for (const char *dir : {"/llm", "/llm/spear", "/llm/spear/bin", "/llm/spear-state",
                                "/llm/candidate", "/work", "/run", "/proc"})
            fs::create_directory(top + dir);
        m.proc = top + "/proc";
        m.run_dir = top + "/run";
        m.process("self", {});
        std::ofstream(parent + "/spear/bin/spearka-chat") << "old";
        if (renamed) {
            fs::rename(parent + "/spear", parent + "/spearka");
            fs::create_directory_symlink("spearka", parent + "/spear");
        }
        m.p = {parent, parent + "/candidate", id, {new_commit, false}, "main", "", "", !renamed,
               {}, top + "/work", ""};
        m.p.image = "spearka:1-project";
        if (layout == IN_PLACE) {
            m.p.candidate = "";
            m.p.branch = "develop";
            m.p.deployed = old_commit;
            m.head = new_commit;
        }
        m.mounts = parent + (renamed ? "/spearka" : "/spear") + "|/opt/llm/spear\n" + parent + "|/opt/llm\n" +
            parent + "/spear-state|/state\n";
        j = {m.p, old_commit, RUNNING, "copy source"};
    }

    /**
     * @brief Removes the directories.
     */

    ~Fixture()
    {
        if (m.lock >= 0)
            close(m.lock);
        fs::remove_all(top);
    }

    /**
     * @brief Runs a bridge on the host, and plans for it as the controller does.
     *
     * @param container  Whether a container runs beside it.
     */

    void run_host_bridge(bool container, bool scoped = false)
    {
        std::string why;
        fs::create_directory(m.state() + "/connect");
        std::ofstream(m.state() + "/connect/control-plane.key") << "key\n";
        setenv("SPEARKA_CONNECT_RUN", m.run_dir.c_str(), 1);
        unsetenv("SPEARKA_BRIDGE_PORT");
        unsetenv("CONTROL_PLANE_API_KEY");
        m.host_bridge({"--spearka-arg=--auto", "--thinking=bounded", "--thinking-budget=4096",
                       "--host-session=" + top + (scoped ? "/spearka-sessions/test/host.sock" : "/host.sock"),
                       "--root=" + m.p.parent + "/candidate",
                       "--root=" + m.p.parent + "/spearka"}, true);
        m.running = container;
        if (!container)
            m.p.container = "";
        require(find_host_bridge(m.p, m, why) && m.p.host.on(), "the bridge of the host: " + why);
        j.plan = m.p;
    }

    /**
     * @brief Checks that the bridge of the host runs with the settings it had.
     *
     * @param what  What was tried.
     */

    void check_host(const std::string &what)
    {
        std::string why;
        Plan now = m.p;
        require(find_host_bridge(now, m, why) && now.host == m.p.host, what + ": bridge as before " + why);
        require(m.host_started.empty() || m.host_started == std::vector<std::string>{"--auto",
                "--thinking=bounded", "--thinking-budget=4096", "--host-session=" + top + "/host.sock",
                "--net-watch"}, what + ": started with every setting");
        require(m.p.container.empty() ? !m.restarted : m.running || m.restarted,
            what + ": a container only where one ran");
    }

    /**
     * @brief Runs the checks of the plan.
     *
     * @return true when they pass.
     */

    bool allowed()
    {
        std::string previous, why;
        return preflight(m.p, m, previous, why) && previous == old_commit;
    }

    /**
     * @brief Checks that the new version is in place and runs.
     *
     * @param what  What was tried.
     */

    void check_new(const std::string &what)
    {
        const std::string now = m.p.parent + "/spearka";
        require(!m.frozen(), what + ": turns are admitted again");
        require(fs::is_symlink(m.p.parent + "/spear"), what + ": former name kept");
        require(m.head == new_commit && m.restarted, what + ": new version runs");
        require(text_of(now + "/bin/spearka-chat") == "new", what + ": new binary");
        require(text_of(now + "/build-maintenance-previous-aaaaaaaaaaaa/spearka-chat") == "old",
            what + ": former binary kept");
        require(load_deployed(m.p) == new_commit, what + ": recorded as deployed");
        require(m.images["spearka:1-project"] == "new" &&
            m.images["spearka-previous:1-project"] == "old", what + ": new image, former kept");
        require(m.images.count("spearka-next:1-project") == 0 &&
            m.images.count("spearka-next:1-project-content") == 0, what + ": no name left over");
    }

    /**
     * @brief Checks that the former version is back and runs.
     *
     * @param what  What was tried.
     */

    void check_old(const std::string &what)
    {
        const std::string now = m.p.parent + (m.p.rename ? "/spear" : "/spearka");
        require(!m.frozen(), what + ": turns are admitted again");
        require(fs::exists(m.p.parent + "/spearka") != m.p.rename && !fs::is_symlink(now),
            what + ": names as before");

        // In place nothing moves while the former container runs.

        const bool untouched = m.p.candidate.empty() && m.running;
        require(m.head == (untouched ? new_commit : old_commit), what + ": source back");
        require(text_of(now + "/bin/spearka-chat") == "old", what + ": former binary back");
        require(m.running || m.restarted, what + ": former version runs");
        require(m.images["spearka:1-project"] == "old", what + ": former image");
        require(m.images.count("spearka-next:1-project") == 0, what + ": no image left over");
    }
};

/**
 * @brief Which containers the plan accepts and refuses.
 */

static void test_preflight()
{
    Fixture f;
    require(f.allowed(), "a terminal session, without a label");
    f.m.label = f.m.p.parent;
    require(f.allowed(), "an editor's container");
    f.m.label = "/elsewhere";
    require(!f.allowed(), "a container of another project");
    f.m.label = "";
    f.m.dirty = true;
    require(!f.allowed(), "a dirty checkout");
    f.m.dirty = false;
    f.m.other_mounts = "/srv/data|/data\n";
    require(f.allowed(), "an unrelated container");
    f.m.other_mounts = f.m.p.parent + "|/x\n";
    require(!f.allowed(), "another container on the directories");
    f.m.other_mounts = f.top + "/work|/x\n";
    require(!f.allowed(), "a container that reaches the journal");
    f.m.other_mounts = "";
    f.m.p.program = f.m.p.parent + "/candidate/build/spearka-maintenance";
    require(!f.allowed(), "a controller the agent can write");
    f.m.p.program = "";
    f.m.p.rename = false;
    require(!f.allowed(), "a plan for renamed directories");
    f.m.p.rename = true;
    f.m.mounts = f.m.p.parent + "/spear|/opt/llm/spear\n";
    require(!f.allowed(), "a container without the state");

    Fixture h(IN_PLACE);
    require(h.allowed(), "the branch of the checkout");
    h.m.p.deployed = "";
    require(!h.allowed(), "nothing known to go back to");
    h.m.p.deployed = old_commit;
    h.m.head = old_commit;
    require(!h.allowed(), "a branch on another commit");
    h.m.head = new_commit;
    h.m.dirty = true;
    require(!h.allowed(), "work that is not committed");

    Fixture g(RENAMED);
    require(g.allowed(), "directories renamed already");
    g.m.p.request.include_data = true;
    require(!g.allowed(), "no data to rename any more");
}

/**
 * @brief A run without incident.
 *
 * @param layout  How the machine is laid out.
 */

static void test_success(Layout layout)
{
    Fixture f(layout);
    std::string why;
    require(execute(f.j, f.m, why) && why.empty() && f.j.state == COMPLETE, "full run");
    f.check_new("full run");
    require(f.m.suspended == 1 && f.m.resumed == 1, "sessions carried over");
}

/**
 * @brief A notice that cannot be shown does not hold the deployment.
 */

static void test_notice_failure()
{
	Fixture f(IN_PLACE);
	std::string why;

	f.m.fail = "/proc/1/fd/1";
	require(execute(f.j, f.m, why) && why.empty() && f.j.state == COMPLETE, "notice not shown: " + why);
	require(f.m.noticed && !f.m.running, "notice not shown: tried, then stopped");
	f.check_new("notice not shown");
}

/**
 * @brief A failure of each command leaves the former version running.
 *
 * @param layout  How the machine is laid out.
 */

static void test_failures(Layout layout)
{
    for (const char *command : {"clone", "ctest --test-dir WORK", "build-tiered.sh",
                                "docker tag spearka-next:1-project spearka:1-project", "suspend", "docker stop", "--apply",
                                "merge --ff-only", "ctest --test-dir CHECKOUT",
                                "--attach spearka-connect start", "--attach spearka-connect status"}) {
        Fixture f(layout);
        std::string why, fail = command;
        if ((layout != FORMER && fail == "--apply") ||
            (layout == IN_PLACE && fail == "merge --ff-only"))
            continue;
        if (auto at = fail.find("WORK"); at != std::string::npos)
            fail.replace(at, 4, f.m.p.work);
        if (auto at = fail.find("CHECKOUT"); at != std::string::npos)
            fail.replace(at, 8, f.m.p.parent);
        f.m.fail = fail;
        require(!execute(f.j, f.m, why) && !why.empty(), fail + ": reported");
        f.check_old(fail);
        const bool early = f.m.suspended == 0 && fail != "suspend";
        require(f.j.state == (early ? REFUSED : ROLLED_BACK), fail + ": state");
        require(f.m.resumed == 0 && f.m.resumed_rolled_back == (early || fail == "suspend" ? 0 : 1),
            fail + ": sessions continue on the former version");
    }

    Fixture f(layout);
    std::string why;
    f.m.fail = "bridge resume";
    require(execute(f.j, f.m, why) && !why.empty() && f.j.state == COMPLETE, "sessions left behind");
    f.check_new("sessions left behind");
}

/**
 * @brief Cut short after any command, a run ends as if it had not been.
 *
 * @param layout  How the machine is laid out.
 */

static void test_interruptions(Layout layout)
{
    for (const char *command : {"clone", "migration", "--build", "build-tiered.sh",
                                "docker tag spearka:1-project spearka-previous",
                                "docker tag spearka-next:1-project spearka:1-project", "suspend", "connect stop", "docker stop",
                                "--apply", "merge --ff-only", "ctest", "connect start",
                                "connect status", "bridge resume"}) {
        Fixture f(layout);
        std::string why;
        bool killed = false;
        const std::string name = command;
        if ((layout != FORMER && (name == "migration" || name == "--apply")) ||
            (layout == IN_PLACE && name == "merge --ff-only"))
            continue;
        f.m.kill = command;
        if (f.m.kill == "migration")
            f.m.kill = "rename-checkouts.py";
        try {
            execute(f.j, f.m, why);
        } catch (const Killed &) {
            killed = true;
        }
        Journal again;
        require(killed && load_journal(f.m.p.work, again) && again.state == RUNNING,
            std::string(command) + ": journal");
        require(execute(again, f.m, why) && again.state == COMPLETE, std::string(command) + ": resumed");
        f.check_new(command);
    }

    for (const char *command : {"--stop", "reset --keep", "switch --quiet", "--rollback",
                                "docker tag spearka-previous", "RESTART"}) {
        const std::string name = command;
        if ((layout != FORMER && name == "--rollback") ||
            name == (layout == IN_PLACE ? "reset --keep" : "switch --quiet"))
            continue;
        Fixture f(layout);
        std::string why;
        f.m.fail = "--attach spearka-connect status";
        f.m.kill = command;
        bool killed = false;
        try {
            execute(f.j, f.m, why);
        } catch (const Killed &) {
            killed = true;
        }
        Journal again;
        require(killed && load_journal(f.m.p.work, again) && again.state == ROLLING_BACK,
            std::string(command) + ": rollback journal");
        require(!execute(again, f.m, why) && again.state == ROLLED_BACK,
            std::string(command) + ": rollback resumed");
        f.check_old(command);
    }
}

/**
 * @brief SPEARKA is found by its state directory, or found closed.
 */

static void test_find_container()
{
    Fixture f(IN_PLACE);
    std::string why;
    bool background = true;
    f.m.p.container = "";
    require(find_container(f.m.p, f.m, background, why) && f.m.p.container == id && !background,
        "a terminal session");
    require(f.allowed(), "a terminal session, once found, may be replaced");
    f.m.label = f.m.p.parent;
    require(find_container(f.m.p, f.m, background, why) && background, "a background container");
    f.m.other_mounts = f.m.p.parent + "/spear-state|/state\n";
    require(!find_container(f.m.p, f.m, background, why), "two of them");
    f.m.other_mounts = "";
    f.m.running = false;
    require(find_container(f.m.p, f.m, background, why) && f.m.p.container.empty(), "none");
}

/**
 * @brief Where nothing ran, the new version is tried, then stopped.
 */

static void test_offline()
{
    for (bool broken : {false, true}) {
        Fixture f(IN_PLACE);
        std::string why;
        f.m.running = false;
        f.j.plan.container = f.m.p.container = "";
        f.m.fail = broken ? "connect status" : "";
        require(execute(f.j, f.m, why) != broken, "closed: result");
        require(!f.m.restarted && f.m.suspended == 0, "closed: nothing left running");
        require(f.m.head == (broken ? old_commit : new_commit), "closed: source");
        require(text_of(f.m.p.parent + "/spearka/bin/spearka-chat") == (broken ? "old" : "new"),
            "closed: binaries");
    }
}

/**
 * @brief A bridge of the host is read whole, or refused.
 */

static void test_find_host_bridge()
{
	Fixture f(IN_PLACE);
	Machine &m = f.m;
	std::string why;
	Plan now = m.p;
	require(find_host_bridge(now, m, why) && !now.host.on(), "none runs");
	f.run_host_bridge(true);

	const HostBridge &host = m.p.host;
	require(host.mode == "auto" && host.thinking == "bounded 4096" && host.watch &&
		host.session == f.top + "/host.sock" && host.root == m.p.parent + "/candidate" &&
		host.run == m.run_dir, "every setting is read");
	require(f.allowed(), "a container beside it");
	m.session = true;
	require(f.allowed(), "and a session it drives");
	bool background = true;
	require(find_container(now, m, background, why) && now.container == id, "which is not the container");
	m.supported = false;
	require(!f.allowed(), "a deployed version that could not run it again");
	m.supported = true;
	fs::resize_file(m.state() + "/connect/control-plane.key", 0);
	require(!f.allowed(), "a tunnel whose key is not kept");
	std::ofstream(m.state() + "/connect/control-plane.key") << "key\n";

	// Without the bridge in the plan it would be started a second time, in a
	// container.

	m.p.host = {};
	require(!f.allowed(), "a plan that does not know the bridge");

	// host_command is not offered where it was not, and the mode is safe.

	const std::string root = "--root=" + m.p.parent + "/spearka";
	m.process("100", m.bridge_line({"--thinking=off", root}));
	require(find_host_bridge(now, m, why) && now.host.session.empty() && now.host.mode == "safe",
		"nothing is added");

	const std::vector<std::vector<std::string>> refused{
		{root},
		{"--thinking=bounded", root},
		{"--thinking=off", "--thinking-budget=5", root},
		{"--thinking=off"},
		{"--thinking=off", "--root=/elsewhere"},
		{"--thinking=off", "--spearka-arg=--fresh", root},
		{"--thinking=off", "--host-session=relative.sock", root},
		{"--thinking=off", "--host-session=", root},
		{"--thinking=off", "--allow-origin", "x", root},
		{"--thinking=off", "--port", "9000", root},
	};
	for (const auto &given : refused) {
		m.process("100", m.bridge_line(given));
		require(!find_host_bridge(now, m, why) && !now.host.on(), "refused: " + given.front());
	}
	m.process("100", m.bridge_line({"--thinking=off", root}));

	// The record of another process, or none, would make the stop do nothing.

	std::ofstream(m.run_dir + "/bridge.pid") << "7\n";
	require(!find_host_bridge(now, m, why), "another process recorded");
	fs::remove(m.run_dir + "/bridge.pid");
	require(!find_host_bridge(now, m, why), "no record");
	std::ofstream(m.run_dir + "/bridge.pid") << "100\n";
	m.process("102", m.bridge_line({"--thinking=off", root}));
	require(!find_host_bridge(now, m, why), "two of them");

	// A container can write any command line, but not be on the host.

	m.process("102", m.bridge_line({"--spearka-arg=--auto", "--thinking=off", root}), "pid:[2]");
	require(find_host_bridge(now, m, why) && now.host.mode == "safe", "a process of a container");
	fs::remove(m.proc + "/102/ns/pid");
	require(!find_host_bridge(now, m, why), "a process that cannot be placed");
	fs::remove_all(m.proc + "/102");

	close(m.lock);
	m.lock = -1;
	require(!find_host_bridge(now, m, why), "a process without the lock");
	fs::remove(m.proc + "/self/ns/pid");
	require(!find_host_bridge(now, m, why), "processes that cannot be read");

	// A lock nobody accounts for is a bridge that would be in the way.

	Fixture g(IN_PLACE);
	g.m.p.container = "";
	g.m.running = false;
	require(g.allowed(), "closed");
	fs::create_directory(g.m.state() + "/connect");
	require(g.m.take_lock() && !g.allowed(), "a bridge that is not found");
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief The bridge of the host goes through a deployment as it was.
 *
 * @param container  Whether a container runs beside it.
 */

static void test_host_session_continuity()
{
    {
        Fixture f(IN_PLACE);
        f.run_host_bridge(true, true);
        std::string previous, why;
        require(!preflight(f.m.p, f.m, previous, why) &&
            why.find("--persistent-host-session") != std::string::npos,
            "container-owned session rejected before stop");
        require(f.m.running && f.m.host_up && f.m.session_probes == 0, "no changes on refusal");
    }
    {
        Fixture f(IN_PLACE);
        f.run_host_bridge(true);
        f.m.session_ready = false;
        require(!f.allowed() && f.m.session_probes > 0 && f.m.running && f.m.host_up,
            "an unreachable independent socket cannot authorize deployment");
    }
    {
        Fixture f(IN_PLACE);
        std::string why;
        f.run_host_bridge(true);
        f.m.session_lost_on_first_restart = true;
        require(!execute(f.j, f.m, why) && f.j.state == ROLLED_BACK,
            "lost host session after restart must roll back: " + why);
        require(f.m.session_probes >= 2, "probe both before and after restart");
        f.check_host("session probe failure rollback");
    }
    unsetenv("SPEARKA_CONNECT_RUN");
}

static void test_host_bridge(bool container)
{
	{
		Fixture f(IN_PLACE);
		std::string why;
		f.run_host_bridge(container);
		f.m.session = true;
		require(execute(f.j, f.m, why) && why.empty() && f.j.state == COMPLETE, "host: full run " + why);
		require(f.m.host_attempts == 1 && !f.m.session, "host: started once, its session ended");
		require(f.m.suspended == 1 && f.m.resumed == 1, "host: sessions carried over");
		require(f.m.head == new_commit, "host: new source");
		require(text_of(f.m.p.parent + "/spearka/bin/spearka-chat") == "new", "host: new binary");
		f.check_host("host: full run");
	}

	for (const char *command : {"bridge suspend", "docker stop -t 30 cccc",
				    "source/docker/spearka-connect stop", "ctest --test-dir CHECKOUT",
				    "docker tag spearka-next:1-project spearka:1-project", "--attach true",
				    "source/docker/spearka-connect start",
				    "source/docker/spearka-connect status"}) {
		const std::string name = command;
		if (!container && (name == "--attach true" || name.starts_with("docker stop")))
			continue;
		Fixture f(IN_PLACE);
		std::string why;
		f.run_host_bridge(container);
		f.m.fail = name;
		if (auto at = f.m.fail.find("CHECKOUT"); at != std::string::npos)
			f.m.fail.replace(at, 8, f.m.p.parent);
		require(!execute(f.j, f.m, why) && f.j.state == ROLLED_BACK, "host: " + name + ": " + why);
		f.check_host("host: " + name);
		require(text_of(f.m.p.parent + "/spearka/bin/spearka-chat") == "old", "host: " + name + ": binary");

		// Until its stop is begun the former bridge is not touched, nor its source.

		const bool untouched = name == "bridge suspend" || name.starts_with("docker stop");
		require(f.m.head == (untouched ? new_commit : old_commit), "host: " + name + ": source");
		require(!untouched || f.m.host_attempts == 0, "host: " + name + ": not started again");
	}

	for (const char *command : {"bridge suspend", "source/docker/spearka-connect stop",
				    "source/docker/spearka-connect start", "source/docker/spearka-connect status",
				    "bridge resume"}) {
		Fixture f(IN_PLACE);
		const std::string name = command;
		std::string why;
		bool killed = false;
		f.run_host_bridge(container);
		f.m.kill = name;
		try {
			execute(f.j, f.m, why);
		} catch (const Killed &) {
			killed = true;
		}
		Journal again;
		require(killed && load_journal(f.m.p.work, again) && again.plan.host == f.m.p.host,
			"host: " + name + ": the journal has the bridge");
		require(execute(again, f.m, why) && again.state == COMPLETE, "host: " + name + ": resumed " + why);
		f.check_host("host: resumed after " + name);
	}
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief Plans for a background container and a terminal beside a bridge of the host.
 *
 * @param f  The fixture.
 */

static void plan_two_containers(Fixture &f)
{
	std::string why;
	bool background = true;

	f.run_host_bridge(true);
	f.m.label = f.m.p.parent;
	f.m.other_mounts = f.m.mounts;
	f.m.session = true;
	require(find_container(f.m.p, f.m, background, why) && !background && f.m.p.container == id &&
		f.m.p.others == std::vector<std::string>{other_id}, "two containers are found: " + why);
	f.j.plan = f.m.p;
}

/**
 * @brief Which sets of containers are accepted beside a bridge of the host.
 */

static void test_several_containers_checks()
{
	Fixture f(IN_PLACE);
	std::string why;
	bool background = true;
	plan_two_containers(f);
	require(f.allowed(), "two containers of SPEARKA");

	// The launcher's container is the one to start again, whatever the order.

	Plan now = f.m.p;
	f.m.label = "";
	f.m.other_label = f.m.p.parent;
	require(find_container(now, f.m, background, why) && now.container == other_id &&
		now.others == std::vector<std::string>{id}, "the background container comes first");
	f.m.label = f.m.p.parent;

	f.m.other_label = "/elsewhere";
	require(!f.allowed(), "a container of another project");
	f.m.other_label = "";
	f.m.other_mounts = f.m.state() + "|/state\n";
	require(!f.allowed(), "a container without the checkout");
	f.m.other_mounts = f.m.mounts;
	f.m.p.others.clear();
	require(!f.allowed(), "a container the plan does not have");
	f.m.p.others = {other_id};

	// One that cannot be read blocks for as long as it runs.

	f.m.fail = "{{end}} " + other_id;
	require(!f.allowed(), "a container that runs and cannot be read");
	require(!find_container(now, f.m, background, why) && why.find("inspected") != std::string::npos,
		"nor is it passed over: " + why);
	f.m.fail = "";
	f.m.vanish = true;
	require(f.allowed() && f.m.other_mounts.empty(), "a container that ended meanwhile");
	f.m.other_mounts = f.m.mounts;
	require(find_container(now, f.m, background, why) && now.container == id && now.others.empty(),
		"which is not planned either: " + why);
	f.m.running = false;
	require(!f.allowed(), "the container to start again must run");

	// The whole set is in the authorization and in the journal.

	require(save_authorization(f.m.p, old_commit, 100), "authorized");
	require(!take_authorization(now, old_commit, 10, why), "another set of containers");
	require(take_authorization(f.m.p, old_commit, 10, why), "this set: " + why);
	Journal read;
	require(save_journal(f.j) && load_journal(f.m.p.work, read) && read.plan.others == f.m.p.others,
		"the journal has the set");
	const std::string path = f.m.p.work + "/journal", good = text_of(path);
	for (const std::string &value : {std::string(), id, other_id + " " + other_id, std::string("dddd")}) {
		std::string bad = good;
		const std::string field = "others=" + other_id;
		require(bad.find(field) != std::string::npos, "the journal names the others");
		std::ofstream(path) << bad.replace(bad.find(field), field.size(), "others=" + value);
		require(!load_journal(f.m.p.work, read), "a journal with the others \"" + value + "\"");
	}
	now = f.m.p;
	now.host = {};
	require(!validate_plan(now), "several containers without a bridge of the host");
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief Several containers are stopped, and one is started, also by a rollback.
 */

static void test_several_containers_runs()
{
	std::string why;
	{
		Fixture f(IN_PLACE);
		plan_two_containers(f);
		require(execute(f.j, f.m, why) && why.empty() && f.j.state == COMPLETE, "two: full run " + why);
		require(!f.m.running && f.m.other_mounts.empty() && !f.m.session, "two: all are stopped");
		require(f.m.containers_started == 1 && f.m.resumed == 1, "two: one replacement");
		f.check_host("two: full run");
	}
	{
		Fixture f(IN_PLACE);
		plan_two_containers(f);
		f.m.fail = "source/docker/spearka-connect status";
		require(!execute(f.j, f.m, why) && f.j.state == ROLLED_BACK, "two: rolled back " + why);
		require(!f.m.running && f.m.other_mounts.empty() && f.m.restarted &&
			f.m.containers_started == 2, "two: the new one is replaced by one former");
		require(f.m.head == old_commit, "two: former source");
		f.check_host("two: rolled back");
	}

	// The one to start again may have been closed: what still runs is left as it is.

	for (bool closed : {false, true}) {
		Fixture f(IN_PLACE);
		plan_two_containers(f);
		f.m.fail = "docker stop -t 30 " + other_id;
		if (closed) {
			f.j.step = "stop container";
			f.m.running = false;
		}
		require(!execute(f.j, f.m, why) && f.j.state == ROLLED_BACK, "two: a stop that fails " + why);
		require(f.m.running != closed && !f.m.other_mounts.empty() && f.m.containers_started == 0 &&
			f.m.host_attempts == 0 && f.m.head == new_commit, "two: nothing changed under them");
	}
	{
		Fixture f(IN_PLACE);
		bool killed = false;
		plan_two_containers(f);
		f.m.kill = "docker stop -t 30 " + other_id;
		try {
			execute(f.j, f.m, why);
		} catch (const Killed &) {
			killed = true;
		}
		Journal again;
		require(killed && f.m.running && load_journal(f.m.p.work, again), "two: cut short between");
		require(execute(again, f.m, why) && again.state == COMPLETE && !f.m.running &&
			f.m.containers_started == 1, "two: resumed " + why);
	}
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief A bridge in the way is not tried twice, and a rollback waits for it.
 */

static void test_host_conflict()
{
	Fixture f(IN_PLACE);
	std::string why;
	f.run_host_bridge(false);
	f.m.seize = true;
	require(!execute(f.j, f.m, why) && f.j.state == ROLLING_BACK, "conflict: rollback incomplete");
	require(f.m.host_attempts == 1 && why.find("another bridge") != std::string::npos,
		"conflict: one attempt, " + why);
	close(f.m.lock);
	f.m.lock = -1;
	require(!execute(f.j, f.m, why) && f.j.state == ROLLED_BACK, "conflict: then rolled back " + why);
	f.check_host("conflict");

	// The bridge a container was to run finds one of the host in its place.

	Fixture g(IN_PLACE);
	g.m.seize = true;
	fs::create_directory(g.m.state() + "/connect");
	require(!execute(g.j, g.m, why) && g.j.state == ROLLING_BACK, "conflict: a container " + why);
	close(g.m.lock);
	g.m.lock = -1;
	require(!execute(g.j, g.m, why) && g.j.state == ROLLED_BACK, "conflict: the container is back");
	g.check_old("conflict");
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief The journal and the authorization are held to the bridge they name.
 */

static void test_host_records()
{
	Fixture f(IN_PLACE);
	std::string why;
	f.run_host_bridge(true);
	require(save_authorization(f.m.p, old_commit, 100), "authorized");
	Plan other = f.m.p;
	other.host.session = "";
	require(!take_authorization(other, old_commit, 10, why), "another bridge");
	require(take_authorization(f.m.p, old_commit, 10, why), "this bridge");

	const std::string path = f.m.p.work + "/journal";
	Journal read;
	require(save_journal(f.j) && load_journal(f.m.p.work, read) && read.plan.host == f.m.p.host, "read back");
	const std::string good = text_of(path);
	for (const auto &[from, to] : std::map<std::string, std::string>{
			{"host_mode=auto", "host_mode="}, {"host_watch=1", "host_watch=2"},
			{"host_thinking=bounded 4096", "host_thinking=bounded"},
			{"host_session=/", "host_session="}, {"host_watch=1\n", ""}}) {
		std::string bad = good;
		const size_t at = bad.find(from);
		require(at != std::string::npos, "the journal has " + from);
		std::ofstream(path) << bad.replace(at, from.size(), to);
		require(!load_journal(f.m.p.work, read), "a journal with " + to + " for " + from);
	}
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief Checks that a deferred run left everything as it was.
 *
 * @param f     The fixture.
 * @param why   What the run reported.
 * @param what  What was tried.
 */

static void check_deferred(Fixture &f, const std::string &why, const std::string &what)
{
	Journal read;

	require(f.j.deferred && f.j.state == DEFERRED, what + ": deferred, " + why);
	require(load_journal(f.m.p.work, read) && read.state == DEFERRED, what + ": in the journal");
	require(f.m.running && !f.m.noticed && !f.m.restarted && f.m.suspended == 0 &&
		f.m.host_attempts == 0, what + ": nothing stopped or told to");
	require(load_deployed(f.m.p).empty(), what + ": not marked as deployed");
	require(f.m.images["spearka:1-project"] == "old" && f.m.images.count("spearka-next:1-project") == 0,
		what + ": no image published or left over");
	require(!f.m.frozen(), what + ": a turn may begin");
}

/**
 * @brief A turn defers the run, which succeeds once the turn is over.
 */

static void test_running_turn()
{
	for (bool host : {false, true}) {
		Fixture f(IN_PLACE);
		std::string why;
		bool busy = false;

		if (host)
			f.run_host_bridge(true);

		int turn = turn_gate_take(f.m.state(), false, busy);

		require(turn >= 0 && !turns_idle(f.m.p, f.m, false, why), "turn: seen before a build");
		require(!execute(f.j, f.m, why), "turn: not deployed");
		check_deferred(f, why, "turn");

		// Each attempt of the timer is refused for as long as the turn runs.

		require(!execute(f.j, f.m, why), "turn: not deployed later either");
		check_deferred(f, why, "turn, again");

		turn_gate_release(turn);
		require(turns_idle(f.m.p, f.m, true, why), "turn: over, " + why);
		require(execute(f.j, f.m, why) && !f.j.deferred && f.j.state == COMPLETE, "turn: deployed, " + why);
		require(f.m.suspended == 1 && f.m.resumed == 1 && !f.m.frozen(), "turn: sessions carried over");
	}
	unsetenv("SPEARKA_CONNECT_RUN");
}

/**
 * @brief A bridge that does not take the lock is asked for its sessions.
 */

static void test_active_session()
{
	Fixture f(IN_PLACE);
	std::string why;

	f.m.active = true;
	require(turns_idle(f.m.p, f.m, false, why), "session: nothing to ask yet");
	require(!execute(f.j, f.m, why), "session: not deployed");
	check_deferred(f, why, "session");
	require(!turns_idle(f.m.p, f.m, true, why), "session: seen before another build");
	f.m.active = false;
	f.m.fail = "suspend --check";
	require(!turns_idle(f.m.p, f.m, true, why) && why.find("cannot be told") != std::string::npos,
		"session: not told idle, " + why);
	f.m.fail = "";
	require(turns_idle(f.m.p, f.m, true, why) && execute(f.j, f.m, why), "session: deployed, " + why);
	f.check_new("session");

	// A container tells that it takes the lock, or is not trusted to be idle.

	Fixture g(IN_PLACE);
	require(turns_gated(g.m.p, g.m), "gated");
	g.m.gated = false;
	require(!turns_gated(g.m.p, g.m), "an image of before");
	g.m.gated = true;
	g.m.supported = false;
	require(!turns_gated(g.m.p, g.m), "a deployed version of before");
}

/**
 * @brief A lock that cannot be used stops nothing.
 */

static void test_unusable_lock()
{
	Fixture f(IN_PLACE);
	std::string why;

	fs::create_directory(f.m.state() + "/turns.lock");
	require(!turns_idle(f.m.p, f.m, false, why), "lock: not told idle");
	require(!execute(f.j, f.m, why) && !f.j.deferred && f.j.state == ROLLED_BACK, "lock: refused, " + why);
	require(f.m.running && !f.m.noticed && f.m.suspended == 0, "lock: nothing stopped");
}

/**
 * @brief Cut short, a run and a rollback wait for the turns begun since.
 */

static void test_turn_after_interruption()
{
	Fixture f(IN_PLACE);
	std::string why;
	bool killed = false, busy = false;

	f.m.kill = "connect stop";
	try {
		execute(f.j, f.m, why);
	} catch (const Killed &) {
		killed = true;
	}

	Journal again;
	int turn = turn_gate_take(f.m.state(), false, busy);

	require(killed && turn >= 0, "since: a controller that died keeps no turn out");
	require(load_journal(f.m.p.work, again) && !execute(again, f.m, why) && again.deferred &&
		again.state == RUNNING && f.m.running, "since: the run waits, " + why);
	turn_gate_release(turn);
	require(execute(again, f.m, why) && again.state == COMPLETE, "since: then ends, " + why);
	f.check_new("since");

	// A rollback that has the new version to stop.

	Fixture g(IN_PLACE);
	Journal back;

	killed = false;
	g.m.kill = "connect start";
	try {
		execute(g.j, g.m, why);
	} catch (const Killed &) {
		killed = true;
	}
	require(killed && load_journal(g.m.p.work, back) && g.m.restarted, "since: the new version runs");
	back.state = ROLLING_BACK;
	turn = turn_gate_take(g.m.state(), false, busy);
	require(!execute(back, g.m, why) && back.deferred && back.state == ROLLING_BACK && g.m.restarted &&
		g.m.head == new_commit, "since: the rollback waits, " + why);
	turn_gate_release(turn);
	require(!execute(back, g.m, why) && !back.deferred && back.state == ROLLED_BACK,
		"since: rolled back, " + why);
	g.check_old("since");
}

/**
 * @brief The standing permission is for one branch, until it is withdrawn.
 */

static void test_automatic()
{
    Fixture f(IN_PLACE);
    Plan p = f.m.p;
    require(!load_automatic(p), "off by default");
    require(save_automatic(p, true) && load_automatic(p), "on");
    p.branch = "main";
    require(!load_automatic(p), "another branch");
    require(save_automatic(p, false) && !load_automatic(f.m.p), "off");
    require(save_automatic(p, false), "off twice");
}

/**
 * @brief An authorization serves once, for its own plan, in time.
 */

static void test_authorization()
{
    Fixture f;
    std::string why;
    const Plan &p = f.m.p;
    const std::string path = p.work + "/authorization";
    require(!take_authorization(p, old_commit, 10, why), "none given");
    require(save_authorization(p, old_commit, 100), "given");
    require(!take_authorization(p, old_commit, 100, why), "expired");
    require(!take_authorization(p, new_commit, 10, why), "main moved");
    Plan other = p;
    other.request.include_data = true;
    require(!take_authorization(other, old_commit, 10, why), "another plan");
    other = p;
    other.container = std::string(64, 'e');
    require(!take_authorization(other, old_commit, 10, why), "another container");
    chmod(path.c_str(), 0644);
    require(!take_authorization(p, old_commit, 10, why), "a file others can read");
    chmod(path.c_str(), 0600);
    require(take_authorization(p, old_commit, 10, why), "accepted");
    require(!take_authorization(p, old_commit, 10, why), "spent");
}

/**
 * @brief What each side makes of what the other writes.
 *
 * The operator may run the controller of the host, which is an earlier commit,
 * on a request this one printed. A redeploy must read the same on both sides;
 * a rebuild must be refused by the earlier one rather than taken for a
 * redeploy, which would leave the base it was asked for unbuilt and say so
 * nowhere.
 */

static void test_request_compatibility()
{
    const std::string commit(40, 'a');
    Request request;

    // A plain redeploy is written without an operation line, as every
    // version writes it, and reads the same on both sides.

    request = Request{commit, false, "redeploy"};
    require(parse_request(format_request(request), request), "a plain redeploy reads back");
    require(request.operation == "redeploy", "and it is a redeploy");
    require(format_request(request) == "SPEARKA-MAINTENANCE/1\noperation=redeploy\ncommit=" +
                                   commit + "\ninclude_data=0\n",
        "and it is written the way every version writes it");
    std::string former_commit;
    bool former_include = false;
    require(former_parse(format_request(request), former_commit, former_include),
        "the earlier controller reads a plain redeploy");
    require(former_commit == commit && !former_include, "with the same fields");

    // A rebuild is read by this one and refused by the earlier one.

    request = Request{commit, false, "rebuild_base"};
    const std::string rebuild = format_request(request);
    require(!rebuild.empty(), "a rebuild is written");
    require(parse_request(rebuild, request) && request.operation == "rebuild_base",
        "and read back as a rebuild");
    require(!former_parse(rebuild, former_commit, former_include),
        "the earlier controller refuses it rather than redeploying");

    // An unknown operation is refused on both sides, and so is every shape
    // that is not exactly one request.

    require(!parse_request("SPEARKA-MAINTENANCE/1\noperation=shell\ncommit=" + commit +
                               "\ninclude_data=0\n",
        request),
        "an unknown operation");
    require(!parse_request("SPEARKA-MAINTENANCE/1\noperation=rebuild_base\ncommit=" + commit +
                               "\ncommand=rm\ninclude_data=0\n",
        request),
        "no command beside the closed operations");
    require(!parse_request("SPEARKA-MAINTENANCE/1\noperation=rebuild_base\ncommit=" + commit,
        request),
        "the flag is not optional");
    require(!parse_request("SPEARKA-MAINTENANCE/2\ncommit=" + commit + "\ninclude_data=0\n",
        request),
        "a later version");

    // --include-data stays bound to the renaming, whatever the operation.

    request = Request{commit, true, "rebuild_base"};
    require(parse_request(format_request(request), request) && request.include_data,
        "a rebuild may carry the data");
    require(parse_request(format_request(Request{commit, true}), request) &&
        request.include_data && request.operation == "redeploy", "a plain one may too");
}

/**
 * @brief The policy is the operator's, is read again every run, and is refused
 *        when it is not one of this host's.
 */

static void test_base_policy()
{
    Fixture f(IN_PLACE);
    const std::string path = f.m.p.work + "/base-policy";
    BasePolicy policy;
    std::string why;
    require(!load_base_policy(path, policy, why) && !why.empty(), "none to begin with");
    require(save_base_policy(path, {}), "and taking one away");

    policy.entity = "reds";
    policy.corpora = "so3,so3-doc";
    policy.private_dir = f.m.p.parent + "/spearka-private";
    policy.checkout = f.m.p.parent + "/spearka";
    require(save_base_policy(path, policy), "written");
    require(load_base_policy(path, policy, why) && policy.entity == "reds", "read back");

    // Revoked: the run that follows must not find it.

    require(save_base_policy(path, {}), "revoked");
    require(!load_base_policy(path, policy, why), "and gone");

    // A policy is read with the same rules as every other file of the state
    // directory: private to this user, a regular file, not a link.

    policy.entity = "reds";
    require(save_base_policy(path, policy), "written again");
    chmod(path.c_str(), 0644);
    require(!load_base_policy(path, policy, why), "a file others can read");
    chmod(path.c_str(), 0600);
    require(load_base_policy(path, policy, why), "private again");

    // What the policy names is checked, so that a policy cannot point the
    // rebuild somewhere the operator did not choose.

    BasePolicy bad = policy;
    bad.checkout = "/opt/llm/../etc";
    require(save_base_policy(path, bad) && !load_base_policy(path, bad, why), "a path that leaves");
    bad = policy;
    bad.checkout = "relative/path";
    require(save_base_policy(path, bad) && !load_base_policy(path, bad, why), "a relative path");
    bad = policy;
    bad.image = "--rm:x";
    require(save_base_policy(path, bad) && !load_base_policy(path, bad, why), "an option as image");
    bad = policy;
    bad.corpora = "";
    require(save_base_policy(path, bad) && !load_base_policy(path, bad, why), "no corpora");
    bad = policy;
    bad.entity = "";
    require(save_base_policy(path, bad) && !load_base_policy(path, bad, why), "no entity");
    save_base_policy(path, {});
}

/**
 * @brief Allows a rebuild of the base in a fixture, and asks for it.
 *
 * @param f  The fixture.
 */

static void allow_rebuild(Fixture &f)
{
    f.m.p.request.operation = "rebuild_base";
    f.m.p.base.entity = "reds";
    f.m.p.base.corpora = "so3";
    f.m.p.base.checkout = f.m.p.parent + "/spearka";
    f.m.p.base.image = "spearka:1-base";
    f.j.plan = f.m.p;
    f.m.images["spearka:1-base"] = "old-base";
    f.m.images["spearka:1-base-content"] = "old-base-content";
}

/**
 * @brief Checks both names of the base, and that no temporary one is left.
 *
 * @param f     The fixture.
 * @param kind  "new" or "old".
 * @param what  What was tried.
 */

static void check_base(Fixture &f, const std::string &kind, const std::string &what)
{
    require(f.m.images["spearka:1-base"] == kind + "-base", what + ": " + kind + " base");
    require(f.m.images["spearka:1-base-content"] == kind + "-base-content",
        what + ": " + kind + " content under it");
    require(f.m.images.count("spearka:1-base-next") == 0 &&
        f.m.images.count("spearka:1-base-next-content") == 0, what + ": no name left over");
    if (kind == "new")
        require(f.m.images["spearka:1-base-previous"] == "old-base" &&
            f.m.images["spearka:1-base-previous-content"] == "old-base-content",
            what + ": former base kept");
}

/**
 * @brief The base goes with its content, through a failure and an interruption.
 */

static void test_base_names()
{
    static const char *const commands[] = {
        "tag spearka:1-base-content spearka:1-base-previous-content",
        "tag spearka:1-base-next-content spearka:1-base-content",
        "tag spearka:1-base spearka:1-base-previous",
        "tag spearka:1-base-next spearka:1-base",
    };
    for (const char *command : commands) {
        std::string why;
        Fixture f(IN_PLACE);
        allow_rebuild(f);
        f.m.fail = command;
        require(!execute(f.j, f.m, why) && f.j.state == ROLLED_BACK, std::string("fails: ") + command);
        check_base(f, "old", std::string("failure of ") + command);

        Fixture g(IN_PLACE);
        allow_rebuild(g);
        g.m.kill = command;
        bool killed = false;
        try {
            execute(g.j, g.m, why);
        } catch (const Killed &) {
            killed = true;
        }
        Journal again;
        require(killed && load_journal(g.m.p.work, again), std::string("cut short: ") + command);
        require(execute(again, g.m, why) && again.state == COMPLETE, std::string("resumed: ") + command);
        check_base(g, "new", std::string("resume after ") + command);
    }

    // A failure after both names were given takes both back.

    Fixture h(IN_PLACE);
    allow_rebuild(h);
    h.m.fail = "spearka-connect status";
    std::string why;
    require(!execute(h.j, h.m, why) && h.j.state == ROLLED_BACK, "a start that fails");
    check_base(h, "old", "rollback after the publication");
}

/**
 * @brief A rebuild runs before anything stops, and is rolled back like the rest.
 */

static void test_rebuild_base()
{
    Fixture f(IN_PLACE);
    allow_rebuild(f);
    std::string why;
    require(execute(f.j, f.m, why) && why.empty() && f.j.state == COMPLETE, "a rebuild runs");
    require(f.m.bases_built == 1, "the base was built");
    check_base(f, "new", "a rebuild");
    require(f.m.suspended == 1 && f.m.resumed == 1, "and the sessions carried over");

    // Without a policy the request names an operation nothing may run.

    Fixture g(IN_PLACE);
    g.m.p.request.operation = "rebuild_base";
    g.j.plan.request.operation = "rebuild_base";
    std::string why_g;
    require(!execute(g.j, g.m, why_g) && g.m.bases_built == 0, "no policy, no rebuild");
    require(g.m.suspended == 0, "and nothing was stopped for it");

    // What a run was allowed is kept in its journal, so that a run cut short
    // rebuilds the same base and resumes on the same permission.

    Fixture h(IN_PLACE);
    allow_rebuild(h);
    std::string why_h;
    require(execute(h.j, h.m, why_h), "a rebuild with a policy runs");
    Journal again;
    require(load_journal(h.m.p.work, again), "its journal reads back");
    require(again.plan.request.operation == "rebuild_base", "and names the operation");
    require(again.plan.base.entity == "reds", "and the policy it was allowed");

    // A rebuild plan is rejected when its policy is not whole: an image or a
    // path left empty never reaches a docker tag.

    for (const char *field : {"image", "corpora", "checkout"}) {
        Fixture k(IN_PLACE);
        k.m.p.request.operation = "rebuild_base";
        k.j.plan.request.operation = "rebuild_base";
        k.m.p.base.entity = "reds";
        k.m.p.base.corpora = "so3";
        k.m.p.base.checkout = k.m.p.parent + "/spearka";
        k.m.p.base.image = "spearka:1-base";
        k.j.plan.base = k.m.p.base;
        if (std::string(field) == "image")
            k.m.p.base.image = "";
        else if (std::string(field) == "corpora")
            k.m.p.base.corpora = "";
        else
            k.m.p.base.checkout = "";
        k.j.plan.base = k.m.p.base;
        std::string why_k;
        require(!validate_plan(k.m.p), std::string("reject an empty base ") + field);
        require(!execute(k.j, k.m, why_k) && !why_k.empty() && k.m.bases_built == 0,
            std::string("an empty base ") + field + " is refused");
    }
}

/**
 * @brief The mailbox is read by the automatic run, once per request.
 */

static void test_mailbox()
{
    Fixture f(IN_PLACE);
    const std::string state = f.m.p.work;
    const std::string path = state + "/request";
    std::string why;

    // Nothing is there to begin with.

    RequestOutcome outcome = take_request(state, new_commit, why);
    require(!outcome.present, "an empty mailbox");
    require(!take_request(state, new_commit, why).present, "still empty");

    // A request that is not exactly one request is refused and moved aside.

    std::ofstream(path) << "not a request\n";
    chmod(path.c_str(), 0600);
    outcome = take_request(state, new_commit, why);
    require(outcome.present && !outcome.taken && !why.empty(), "a malformed request");
    require(!fs::exists(path), "and it is moved aside");
    require(!take_request(state, new_commit, why).present, "the mailbox is empty again");

    // A request for another commit is refused.

    std::ofstream(path) << format_request(Request{old_commit, false, "redeploy"});
    chmod(path.c_str(), 0600);
    outcome = take_request(state, new_commit, why);
    require(outcome.present && !outcome.taken && why.find("head") != std::string::npos,
        "a request for another commit");
    require(!fs::exists(path), "and it is moved aside");

    // A redeploy request naming the head is taken.

    std::ofstream(path) << format_request(Request{new_commit, false, "redeploy"});
    chmod(path.c_str(), 0600);
    outcome = take_request(state, new_commit, why);
    require(outcome.present && outcome.taken && outcome.request.commit == new_commit,
        "a redeploy is taken");
    require(outcome.request.operation == "redeploy", "and it is a redeploy");
    require(!fs::exists(path), "and the request is moved aside");

    // A rebuild request with no policy is refused.

    std::ofstream(path) << format_request(Request{new_commit, false, "rebuild_base"});
    chmod(path.c_str(), 0600);
    outcome = take_request(state, new_commit, why);
    require(outcome.present && !outcome.taken && why.find("policy") != std::string::npos,
        "a rebuild with no policy");
    require(!fs::exists(path), "and it is moved aside");

    // A rebuild request with a policy is taken, and carries the policy.

    BasePolicy policy;
    policy.entity = "reds";
    policy.corpora = "so3";
    policy.checkout = f.m.p.parent + "/spearka";
    policy.image = "spearka:1-base";
    require(save_base_policy(state + "/base-policy", policy), "a policy is written");
    std::ofstream(path) << format_request(Request{new_commit, false, "rebuild_base"});
    chmod(path.c_str(), 0600);
    outcome = take_request(state, new_commit, why);
    require(outcome.present && outcome.taken, "a rebuild with a policy is taken");
    require(outcome.request.operation == "rebuild_base", "and it is a rebuild");
    require(outcome.base.entity == "reds" && outcome.base.corpora == "so3",
        "and it carries the policy");

    // The policy is read again for every run: taking it away ends the permission.

    require(save_base_policy(state + "/base-policy", {}), "the policy is taken away");
    std::ofstream(path) << format_request(Request{new_commit, false, "rebuild_base"});
    chmod(path.c_str(), 0600);
    outcome = take_request(state, new_commit, why);
    require(outcome.present && !outcome.taken, "a rebuild after the policy is taken away");
    require(!fs::exists(path), "and it is moved aside");

    // The mailbox is a regular file of this user: a symlink is not read as one.

    std::string link = state + "/request-symlink";
    require(!fs::exists(path), "the mailbox is free");
    fs::create_symlink("/etc/passwd", path);
    outcome = take_request(state, new_commit, why);
    require(!outcome.present, "a symlink is not a request");
    fs::remove(path);
    fs::remove(link);
}

/**
 * @brief The inbox is read by the operator, once per proposal.
 */

static void test_proposal()
{
    Fixture f(IN_PLACE);
    const std::string state = f.m.p.work;
    const std::string path = state + "/proposal";
    std::string why;

    // A proposal that is not exactly one proposal is refused and moved aside.

    std::ofstream(path) << "not a proposal\n";
    chmod(path.c_str(), 0600);
    ProposalOutcome outcome = take_proposal(state, new_commit, why);
    require(outcome.present && !outcome.taken && !why.empty(), "a malformed proposal");
    require(!fs::exists(path), "and it is moved aside");
    require(!take_proposal(state, new_commit, why).present, "the inbox is empty again");

    // A proposal naming a branch, or no commit at all, is refused.

    std::ofstream(path) << "SPEARKA-PROPOSAL/1\noperation=redeploy\ncommit=main\n"
                           "include_data=0\n";
    chmod(path.c_str(), 0600);
    outcome = take_proposal(state, new_commit, why);
    require(outcome.present && !outcome.taken, "a proposal naming a branch");

    // A proposal for another commit is refused.

    std::ofstream(path) << format_proposal(Proposal{old_commit, false, "redeploy"});
    chmod(path.c_str(), 0600);
    outcome = take_proposal(state, new_commit, why);
    require(outcome.present && !outcome.taken && why.find("head") != std::string::npos,
        "a proposal for another commit");
    require(!fs::exists(path), "and it is moved aside");

    // A redeploy proposal naming the head is taken.

    std::ofstream(path) << format_proposal(Proposal{new_commit, false, "redeploy"});
    chmod(path.c_str(), 0600);
    outcome = take_proposal(state, new_commit, why);
    require(outcome.present && outcome.taken && outcome.proposal.commit == new_commit,
        "a redeploy proposal is taken");
    require(outcome.proposal.operation == "redeploy", "and it is a redeploy");
    require(!fs::exists(path), "and it is moved aside");

    // A rebuild proposal with no policy is refused.

    std::ofstream(path) << format_proposal(Proposal{new_commit, false, "rebuild_base"});
    chmod(path.c_str(), 0600);
    outcome = take_proposal(state, new_commit, why);
    require(outcome.present && !outcome.taken && why.find("policy") != std::string::npos,
        "a rebuild proposal with no policy");
    require(!fs::exists(path), "and it is moved aside");

    // A rebuild proposal with a policy is taken, and carries the policy.

    BasePolicy policy;
    policy.entity = "reds";
    policy.corpora = "so3";
    policy.checkout = f.m.p.parent + "/spearka";
    policy.image = "spearka:1-base";
    require(save_base_policy(state + "/base-policy", policy), "a policy is written");
    std::ofstream(path) << format_proposal(Proposal{new_commit, false, "rebuild_base"});
    chmod(path.c_str(), 0600);
    outcome = take_proposal(state, new_commit, why);
    require(outcome.present && outcome.taken, "a rebuild proposal with a policy is taken");
    require(outcome.proposal.operation == "rebuild_base", "and it is a rebuild");
    require(outcome.base.entity == "reds" && outcome.base.corpora == "so3",
        "and it carries the policy");

    // The inbox is a regular file of this user: a symlink is not read as one.

    require(!fs::exists(path), "the inbox is free");
    fs::create_symlink("/etc/passwd", path);
    outcome = take_proposal(state, new_commit, why);
    require(!outcome.present, "a symlink is not a proposal");
    fs::remove(path);
}

/**
 * @brief The unprivileged inbox carries a proposal from the chat to the host.
 *
 * The producer writes into the one private directory the operator configured,
 * and the host reads it back under the same rules as every other file of the
 * state. The producer never reads the state directory, and the host never
 * takes a path a proposal named.
 */

static void test_unprivileged_inbox()
{
	Fixture f(IN_PLACE);
	const std::string top = f.top;
	const std::string inbox = top + "/inbox";
	const std::string state = f.m.p.work;
	const std::string text = format_proposal(Proposal{new_commit, false, "redeploy"});
	const std::string path = inbox + "/proposal";
	const std::string config_path = state + "/inbox-config";
	std::string why;
	InboxConfig config;
	Proposal received;

	require(!load_inbox_config(config_path, config, why).empty(), "no configuration");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::refused,
		"no inbox is taken");
	require(!submit_proposal(inbox, text).empty() && !fs::exists(inbox),
		"producer cannot create the inbox");
	fs::create_directory(inbox);
	chmod(inbox.c_str(), 0700);
	require(submit_proposal(inbox, text).empty(), "proposal is submitted");
	require(!take_proposal(state, new_commit, why).present && fs::exists(path),
		"host does not read without opt-in");
	require(!submit_proposal(inbox, text).empty(), "second pending submission refused");

	std::ofstream(config_path) << inbox << "\n";
	chmod(config_path.c_str(), 0600);
	require(load_inbox_config(config_path, config, why).empty(), "host configures");
	require(config.inbox == inbox, "config names the inbox");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::received &&
		received.commit == new_commit && received.operation == "redeploy",
		"host receives exact proposal");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::empty &&
		received.commit.empty(), "empty is distinct from reception");

	require(submit_proposal(inbox, format_proposal(Proposal{old_commit, false, "redeploy"})).empty(),
		"stale proposal is submitted");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::refused,
		"another commit is refused");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::empty,
		"inbox empty after refusal");

	require(submit_proposal(inbox, "not a proposal\n").empty(), "malformed submission");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::refused,
		"malformed proposal refused");

	fs::create_symlink("/etc/passwd", path);
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::refused,
		"symlink refused");
	require(!fs::is_symlink(path), "symlink removed without following it");

	const std::string target = top + "/target";
	std::ofstream(target) << text;
	chmod(target.c_str(), 0600);
	fs::create_hard_link(target, path);
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::refused,
		"actual hard link refused");
	require(fs::exists(target) && !fs::exists(path), "hard link target preserved");

	std::ofstream(inbox + "/.proposal.tmp") << text;
	require(!submit_proposal(inbox, text).empty(), "unfinished staging is not overwritten");
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::empty,
		"staging is not visible to consumer");
	fs::remove(inbox + "/.proposal.tmp");
	require(submit_proposal(inbox, text).empty(), "valid proposal submitted after cleanup");
	std::ofstream(inbox + "/.proposal.claimed") << "existing claim";
	require(take_inbox_proposal(config, new_commit, received, why) == InboxStatus::refused &&
		fs::exists(path), "existing claim is not overwritten");
	fs::remove(inbox + "/.proposal.claimed");

	// Exercise the host's actual proposal intake, not just the file transport.
	ProposalOutcome outcome = take_proposal(state, new_commit, why);
	require(outcome.present && outcome.taken && outcome.proposal.commit == new_commit,
		"host intake accepts proposal with protected opt-in");
	require(!take_proposal(state, new_commit, why).present, "no repeated read");
	require(submit_proposal(inbox, text).empty(), "same proposal resubmitted");
	outcome = take_proposal(state, new_commit, why);
	require(outcome.present && !outcome.taken && why.find("receipt") != std::string::npos,
		"protected receipt rejects duplicate submission");

	require(submit_proposal(inbox, format_proposal(Proposal{new_commit, false, "rebuild_base"})).empty(),
		"rebuild proposed");
	outcome = take_proposal(state, new_commit, why);
	require(outcome.present && !outcome.taken && why.find("policy") != std::string::npos,
		"host policy independently required");

	BasePolicy policy;
	policy.entity = "reds";
	policy.corpora = "so3";
	policy.checkout = f.m.p.parent + "/spearka";
	policy.image = "spearka:1-base";
	require(save_base_policy(state + "/base-policy", policy), "host installs base policy");
	require(submit_proposal(inbox, format_proposal(Proposal{new_commit, false, "rebuild_base"})).empty(),
		"rebuild proposed with host policy");
	outcome = take_proposal(state, new_commit, why);
	require(outcome.present && outcome.taken && outcome.proposal.operation == "rebuild_base" &&
		outcome.base.entity == "reds" && outcome.base.corpora == "so3",
		"rebuild intake carries independent host policy");

	require(submit_proposal(inbox, format_proposal(Proposal{new_commit, true, "redeploy"})).empty(),
		"data-bearing proposal submitted");
	outcome = take_proposal(state, new_commit, why);
	require(outcome.present && !outcome.taken && why.find("data") != std::string::npos,
		"unprivileged transport cannot grant data access");

	const std::string foreign = top + "/foreign";
	fs::create_directory(foreign);
	chmod(foreign.c_str(), 0777);
	require(!submit_proposal(foreign, text).empty(), "public directory refused");
	fs::create_symlink(inbox, top + "/alias");
	require(!submit_proposal(top + "/alias", text).empty(), "symlinked inbox refused");
	require(!inbox_error(inbox + "/..").empty() && !inbox_error(inbox + "/.").empty(),
		"terminal dot segments refused");
	require(!inbox_error(inbox + "/").empty() && !inbox_error("relative/path").empty(),
		"noncanonical paths refused");
	require(!submit_proposal(inbox, std::string(256, 'x') + "\n").empty(),
		"oversized submission refused");

	std::ofstream(config_path) << state << "\n";
	outcome = take_proposal(state, new_commit, why);
	require(outcome.present && !outcome.taken, "protected state cannot be configured as inbox");
	std::ofstream(config_path) << "relative\n";
	require(!load_inbox_config(config_path, config, why).empty() && config.inbox.empty(),
		"invalid config clears previous opt-in");
}

/**
 * @brief Runs every test of this file.
 *
 * @return 0; the first failure ends the program with 1.
 */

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
    test_request_compatibility();
    Plan invalid{"/opt/llm", "/opt/llm/../candidate", id, original, "main", "", "", false, {},
                 "", ""};
    require(!validate_plan(invalid), "reject path traversal");
    invalid.candidate = "";
    invalid.branch = "--orphan";
    require(!validate_plan(invalid), "reject an option as a branch");
    invalid.branch = "develop";
    invalid.image = "spearka";
    require(!validate_plan(invalid), "reject an image without a tag");
    invalid.image = "--rm:x";
    require(!validate_plan(invalid), "reject an option as an image");
    invalid.image = "reg.example:5050/a/spearka:1-project";
    require(validate_plan(invalid), "a branch in place");
    test_preflight();
    for (Layout layout : {FORMER, RENAMED, IN_PLACE}) {
        test_success(layout);
        test_failures(layout);
        test_interruptions(layout);
    }
    test_notice_failure();
    test_find_container();
    test_offline();
    test_find_host_bridge();
    test_host_session_continuity();
    test_host_bridge(false);
    test_host_bridge(true);
    test_several_containers_checks();
    test_several_containers_runs();
    test_host_conflict();
    test_host_records();
    test_running_turn();
    test_active_session();
    test_unusable_lock();
    test_turn_after_interruption();
    test_automatic();
    test_authorization();
    test_base_policy();
    test_rebuild_base();
    test_base_names();
    test_mailbox();
    test_proposal();
    test_unprivileged_inbox();
    std::puts("Maintenance controller fixture: OK");
}
