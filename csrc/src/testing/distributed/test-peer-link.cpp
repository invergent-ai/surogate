// Copyright (c) 2026, Invergent SA, developed by Flavius Burca
// SPDX-License-Identifier: Apache-2.0
//
// PeerLink: the liveness link between data-parallel pipelines (CPU only, socket pairs).

#include <catch2/catch_test_macros.hpp>

#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <thread>
#include <vector>

#include "utilities/pair_comm.h"

namespace {

std::vector<int> socket_pair() {
    int fds[2] = {-1, -1};
    REQUIRE(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    return {fds[0], fds[1]};
}

}  // namespace

TEST_CASE("PeerLink stays alive while every peer keeps its end open", "[dpp_dp][peer_link]") {
    auto a = socket_pair();
    auto b = socket_pair();
    PeerLink link({a[0], b[0]});
    CHECK(link.size() == 2);
    CHECK(link.alive());
    CHECK(link.alive());  // polling consumes nothing
    ::close(a[1]);
    ::close(b[1]);
}

TEST_CASE("PeerLink notices a peer that closed its end", "[dpp_dp][peer_link]") {
    auto a = socket_pair();
    auto b = socket_pair();
    PeerLink link({a[0], b[0]});
    REQUIRE(link.alive());
    ::close(b[1]);  // one peer goes (abort or process exit)
    CHECK_FALSE(link.alive());
    CHECK_FALSE(link.alive());  // stays down
    ::close(a[1]);
}

TEST_CASE("PeerLink close_all tells the peers and is idempotent", "[dpp_dp][peer_link]") {
    auto a = socket_pair();
    auto peer_side = socket_pair();
    PeerLink mine({a[0]});
    PeerLink theirs({a[1]});
    PeerLink unrelated({peer_side[0]});
    REQUIRE(theirs.alive());
    mine.close_all();
    mine.close_all();
    CHECK_FALSE(mine.alive());
    CHECK_FALSE(theirs.alive());  // the other end sees the close at once
    CHECK(unrelated.alive());
    ::close(peer_side[1]);
}

TEST_CASE("PeerLink can be polled from several threads", "[dpp_dp][peer_link]") {
    auto a = socket_pair();
    PeerLink link({a[0]});
    std::vector<std::thread> threads;
    std::vector<int> seen(8, 0);
    for (int t = 0; t < 8; ++t)
        threads.emplace_back([&, t] {
            for (int i = 0; i < 1000; ++i)
                seen[static_cast<std::size_t>(t)] += link.alive() ? 1 : 0;
        });
    for (auto& t : threads)
        t.join();
    for (int s : seen)
        CHECK(s == 1000);
    ::close(a[1]);
}

TEST_CASE("PeerLink descriptors are not kept by a forked child", "[dpp_dp][peer_link]") {
    // A child that outlived a killed parent would otherwise hold the connection open, and the peers would not see
    // the parent go.
    auto a = socket_pair();
    PeerLink link({a[0]});
    const int fd = a[0];
    const pid_t pid = ::fork();
    REQUIRE(pid >= 0);
    if (pid == 0) {
        const bool closed = ::fcntl(fd, F_GETFD) == -1;
        ::_exit(closed ? 0 : 1);
    }
    int status = 0;
    REQUIRE(::waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status));
    CHECK(WEXITSTATUS(status) == 0);
    CHECK(link.alive());  // the parent's connection is untouched
    ::close(a[1]);
}

TEST_CASE("PeerLink closes the valid descriptors when one is invalid", "[dpp_dp][peer_link]") {
    auto a = socket_pair();
    CHECK_THROWS(PeerLink({a[0], -1}));
    PeerLink other_end({a[1]});
    CHECK_FALSE(other_end.alive());  // a[0] was closed: the peer is not left waiting on it
}

TEST_CASE("PeerLink without connections is always alive", "[dpp_dp][peer_link]") {
    PeerLink none({});
    CHECK(none.alive());
    CHECK_THROWS(PeerLink({-1}));
}
