# SPDX-License-Identifier: BSD-3-Clause
# BSD 3-Clause License
#
# Copyright (c) 2018-2026, Trent Nelson <trent@trent.me>
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Build the generated table and its test and benchmark programs with GNU Make.
# Each fragment describes one product. Keep its objects separate so shared
# and static builds of the same C source can use different compiler flags.

ifeq ($(strip $(BUILD_DIR)),)
override BUILD_DIR := build
endif
ifeq ($(strip $(TARGET_DIR)),)
override TARGET_DIR := .
endif
include main.mk

.PHONY: all clean
all:

ifeq ($(origin ARFLAGS),default)
ARFLAGS := rcs
endif

# Apple ld looks for .dylib or .a with -l. Link the generated .so by path
# instead, so a concurrent archive build cannot affect library selection.
ifeq ($(shell uname -s),Darwin)
shared_flags = -Wl,-install_name,@loader_path/$(TARGET)
libraries = $(addprefix $(TARGET_DIR)/,$(TGT_PREREQS))
else
libraries = $(TGT_LDLIBS)
endif

# Expand the fragment's settings now, leaving automatic variables and
# user-supplied command flags for make to expand when it runs the recipe.
define table_rules
ifeq ($(filter $(CLEAN_ONLY),$(TARGET)),)
all: $(TARGET_DIR)/$(TARGET)

$(objdir)/%.o: %.c Makefile main.mk $(1)
	@mkdir -p "$$(@D)"
	$$(CC) $$(CPPFLAGS) $$(CFLAGS) $(TGT_CFLAGS) \
	    $(addprefix -I,$(INCDIRS) $(SRC_INCDIRS)) -MMD -MP -c "$$<" -o "$$@"

$(TARGET_DIR)/$(TARGET): $(objects) $(addprefix $(TARGET_DIR)/,$(TGT_PREREQS))
	@mkdir -p "$$(@D)"
ifeq ($(suffix $(TARGET)),.a)
	$$(RM) "$$@.tmp"
	$$(AR) $$(ARFLAGS) "$$@.tmp" $(objects)
	mv -f "$$@.tmp" "$$@"
else
	$$(CC) $$(LDFLAGS) $(TGT_LDFLAGS) $(if $(filter %.so,$(TARGET)),$(shared_flags)) \
	    -o "$$@" $(objects) $(libraries) $$(LDLIBS)
endif

-include $(objects:.o=.d)
else
# A previous full build can leave programs that cannot use the new library.
ifneq ($(wildcard $(TARGET_DIR)/$(TARGET)),)
all: clean_$(TARGET)
endif
endif

# A previous generation can have extra objects, e.g. table values.
.PHONY: clean_$(TARGET)
clean: clean_$(TARGET)
clean_$(TARGET):
	$$(RM) "$(TARGET_DIR)/$(TARGET)" "$(objdir)"/*.o "$(objdir)"/*.d
ifeq ($(suffix $(TARGET)),.a)
	$$(RM) "$(TARGET_DIR)/$(TARGET).tmp"
endif
endef

define load_fragment
$(eval TGT_CFLAGS :=)
$(eval TGT_LDFLAGS :=)
$(eval TGT_LDLIBS :=)
$(eval TGT_PREREQS :=)
$(eval include $(1))
$(eval override objdir := $(BUILD_DIR)/$(TARGET).objs)
$(eval objects := $(addprefix $(objdir)/,$(SOURCES:.c=.o)))
$(eval $(call table_rules,$(1)))
endef

# GNU Make 3.81 requires an empty expansion at the top level.
$(strip $(foreach file,$(SUBMAKEFILES),$(call load_fragment,$(file))))
