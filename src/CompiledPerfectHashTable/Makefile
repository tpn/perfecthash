# Copyright (c) 2018-2026, Trent Nelson <trent@trent.me>
# SPDX-License-Identifier: Apache-2.0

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
