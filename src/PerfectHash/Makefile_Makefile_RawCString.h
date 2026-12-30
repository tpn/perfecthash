//
// Auto-generated.
//

DECLSPEC_ALIGN(16)
const CHAR MakefileMakefileRawCStr[] =
    "# Copyright (c) 2018-2026, Trent Nelson <trent@trent.me>\n"
    "# SPDX-License-Identifier: Apache-2.0\n"
    "\n"
    "# Build the generated table and its test and benchmark programs with GNU Make.\n"
    "# Each fragment describes one product. Keep its objects separate so shared\n"
    "# and static builds of the same C source can use different compiler flags.\n"
    "\n"
    "ifeq ($(strip $(BUILD_DIR)),)\n"
    "override BUILD_DIR := build\n"
    "endif\n"
    "ifeq ($(strip $(TARGET_DIR)),)\n"
    "override TARGET_DIR := .\n"
    "endif\n"
    "include main.mk\n"
    "\n"
    ".PHONY: all clean\n"
    "all:\n"
    "\n"
    "ifeq ($(origin ARFLAGS),default)\n"
    "ARFLAGS := rcs\n"
    "endif\n"
    "\n"
    "# Apple ld looks for .dylib or .a with -l. Link the generated .so by path\n"
    "# instead, so a concurrent archive build cannot affect library selection.\n"
    "ifeq ($(shell uname -s),Darwin)\n"
    "shared_flags = -Wl,-install_name,@loader_path/$(TARGET)\n"
    "libraries = $(addprefix $(TARGET_DIR)/,$(TGT_PREREQS))\n"
    "else\n"
    "libraries = $(TGT_LDLIBS)\n"
    "endif\n"
    "\n"
    "# Expand the fragment's settings now, leaving automatic variables and\n"
    "# user-supplied command flags for make to expand when it runs the recipe.\n"
    "define table_rules\n"
    "ifeq ($(filter $(CLEAN_ONLY),$(TARGET)),)\n"
    "all: $(TARGET_DIR)/$(TARGET)\n"
    "\n"
    "$(objdir)/%.o: %.c Makefile main.mk $(1)\n"
    "\t@mkdir -p \"$$(@D)\"\n"
    "\t$$(CC) $$(CPPFLAGS) $$(CFLAGS) $(TGT_CFLAGS) \\\n"
    "\t    $(addprefix -I,$(INCDIRS) $(SRC_INCDIRS)) -MMD -MP -c \"$$<\" -o \"$$@\"\n"
    "\n"
    "$(TARGET_DIR)/$(TARGET): $(objects) $(addprefix $(TARGET_DIR)/,$(TGT_PREREQS))\n"
    "\t@mkdir -p \"$$(@D)\"\n"
    "ifeq ($(suffix $(TARGET)),.a)\n"
    "\t$$(RM) \"$$@.tmp\"\n"
    "\t$$(AR) $$(ARFLAGS) \"$$@.tmp\" $(objects)\n"
    "\tmv -f \"$$@.tmp\" \"$$@\"\n"
    "else\n"
    "\t$$(CC) $$(LDFLAGS) $(TGT_LDFLAGS) $(if $(filter %.so,$(TARGET)),$(shared_flags)) \\\n"
    "\t    -o \"$$@\" $(objects) $(libraries) $$(LDLIBS)\n"
    "endif\n"
    "\n"
    "-include $(objects:.o=.d)\n"
    "else\n"
    "# A previous full build can leave programs that cannot use the new library.\n"
    "ifneq ($(wildcard $(TARGET_DIR)/$(TARGET)),)\n"
    "all: clean_$(TARGET)\n"
    "endif\n"
    "endif\n"
    "\n"
    "# A previous generation can have extra objects, e.g. table values.\n"
    ".PHONY: clean_$(TARGET)\n"
    "clean: clean_$(TARGET)\n"
    "clean_$(TARGET):\n"
    "\t$$(RM) \"$(TARGET_DIR)/$(TARGET)\" \"$(objdir)\"/*.o \"$(objdir)\"/*.d\n"
    "ifeq ($(suffix $(TARGET)),.a)\n"
    "\t$$(RM) \"$(TARGET_DIR)/$(TARGET).tmp\"\n"
    "endif\n"
    "endef\n"
    "\n"
    "define load_fragment\n"
    "$(eval TGT_CFLAGS :=)\n"
    "$(eval TGT_LDFLAGS :=)\n"
    "$(eval TGT_LDLIBS :=)\n"
    "$(eval TGT_PREREQS :=)\n"
    "$(eval include $(1))\n"
    "$(eval override objdir := $(BUILD_DIR)/$(TARGET).objs)\n"
    "$(eval objects := $(addprefix $(objdir)/,$(SOURCES:.c=.o)))\n"
    "$(eval $(call table_rules,$(1)))\n"
    "endef\n"
    "\n"
    "# GNU Make 3.81 requires an empty expansion at the top level.\n"
    "$(strip $(foreach file,$(SUBMAKEFILES),$(call load_fragment,$(file))))\n"
;

const STRING MakefileMakefileRawCString = {
    sizeof(MakefileMakefileRawCStr) - sizeof(CHAR),
    sizeof(MakefileMakefileRawCStr),
#ifdef _WIN64
    0,
#endif
    (PCHAR)&MakefileMakefileRawCStr,
};

#ifndef RawCString
#define RawCString (&MakefileMakefileRawCString)
#endif
