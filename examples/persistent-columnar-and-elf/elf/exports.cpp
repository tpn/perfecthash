// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0
extern "C" {
int Older() { return 1; }
int Historic() { return 9; }
__asm__(".symver Historic,NonDefault@V1");
int Latest() { return 2; }
__asm__(".symver Older,Versioned@V1");
__asm__(".symver Latest,Versioned@@V2");
__attribute__((weak)) int Weak() { return 3; }
__attribute__((visibility("protected"))) int Protected() { return 4; }
__attribute__((visibility("hidden"))) int Hidden() { return 5; }
}
namespace Demo {
int Shared(int X) { return X; }
#ifndef PEER
int Name(int X) { return X; }
#endif
}

// Only an interior byte differs. Neither end sampled by PhString can
// distinguish the two definitions or a third, absent spelling.
#define END64 "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
#define END128 END64 END64
extern "C" int First() asm(END128 "X" END128 END64);
extern "C" int Second() asm(END128 "Y" END128 END64);
int First() { return 10; }
int Second() { return 11; }
