// Copyright (c) 2026 PerfectHash contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdexcept>
#ifdef _WIN32
#include <conio.h>
#include <io.h>
#else
#include <termios.h>
#include <unistd.h>
#endif

struct Terminal {
#ifndef _WIN32
    termios saved;
#endif

    Terminal()
    {
#ifdef _WIN32
        if (!_isatty(0)) {
            throw std::runtime_error("expected a console");
        }
#else
        if (tcgetattr(0, &saved)) {
            throw std::runtime_error("expected a terminal");
        }
        auto current = saved;
        current.c_lflag &= ~(ICANON | ECHO | ISIG);
        current.c_cc[VMIN] = 0;
        current.c_cc[VTIME] = 0;
        if (tcsetattr(0, TCSANOW, &current)) {
            throw std::runtime_error("cannot configure terminal");
        }
#endif
    }

    int poll()
    {
#ifdef _WIN32
        return _kbhit() ? _getch() : -1;
#else
        unsigned char key;
        return read(0, &key, 1) == 1 ? key : -1;
#endif
    }

    ~Terminal()
    {
#ifndef _WIN32
        tcsetattr(0, TCSANOW, &saved);
#endif
    }
};
