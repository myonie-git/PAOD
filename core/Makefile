# PAOD native parts. Needs only gcc and the C library headers: no CUDA header, no CUDA install.
CC      ?= gcc
CFLAGS  ?= -O2 -g -Wall -Wextra -Wno-unused-function -Wno-unused-parameter -Wno-nonnull-compare -fno-strict-aliasing
LIBFLAGS = -fPIC -shared -fvisibility=hidden -pthread -I.
B = build

LIBS  = $(B)/libpaod_trace.so $(B)/libpaod_host.so $(B)/libpaod_guest.so $(B)/libpaod_kvlend.so $(B)/libppb2.so
BINS  = $(B)/paod-arbiter $(B)/paod-stat $(B)/paod-wintest $(B)/paod-awake $(B)/t_auto_unit
HDRS  = pd_common.h pd_gate.h pd_interpose.h

all: $(LIBS) $(BINS)

$(B):
	mkdir -p $(B)

$(B)/libpaod_trace.so: trace.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) $(LIBFLAGS) -o $@ trace.c -ldl

$(B)/libpaod_host.so: host.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) $(LIBFLAGS) -o $@ host.c -ldl

$(B)/libpaod_guest.so: guest.c guest_auto.h guest_seg.h guest_vram.h guest_plan_api.h guest_bubble.h paod.h pd_plan.h $(HDRS) | $(B)
	$(CC) $(CFLAGS) $(LIBFLAGS) -o $@ guest.c -ldl

$(B)/libpaod_kvlend.so: kvlend/kvlend_host.c kvlend/kvlend.map | $(B)
	$(CC) $(CFLAGS) $(LIBFLAGS) -Wl,--version-script=kvlend/kvlend.map -o $@ kvlend/kvlend_host.c -ldl

$(B)/paod-arbiter: arbiter.c pd_common.h pd_gate.h paod_slack.h | $(B)
	$(CC) $(CFLAGS) -pthread -I. -o $@ arbiter.c -ldl

$(B)/paod-stat: tools/paod_stat.c pd_common.h pd_gate.h | $(B)
	$(CC) $(CFLAGS) -I. -o $@ tools/paod_stat.c

$(B)/paod-awake: tools/paod_awake.c pd_gate.h | $(B)
	$(CC) $(CFLAGS) -I. -o $@ tools/paod_awake.c

$(B)/paod-wintest: tools/paod_wintest.c paod.h $(B)/libpaod_guest.so
	$(CC) $(CFLAGS) -I. -o $@ tools/paod_wintest.c -L$(B) -lpaod_guest -Wl,-rpath,'$$ORIGIN'

# Training bubbles (bubble/README.md). libppb2.so is preloaded into the training job; guests open the same file for
# the window calls. The flags are those of every measured build.
$(B)/libppb2.so: bubble/ppb2.c | $(B)
	$(CC) -O2 -shared -fPIC -Wall -Wextra -fvisibility=hidden -o $@ bubble/ppb2.c -ldl -lpthread -lrt

# Not part of `all`: the CPU-only stand-in for NCCL and the CUDA driver (bubble/tests/mock) and the NCCL timeline
# probe of the data-parallel runs (bubble/tests/dp).
$(B)/ppb2-mock/mock_gpu.so: bubble/tests/mock/mock_gpu.c | $(B)
	mkdir -p $(B)/ppb2-mock
	$(CC) -O2 -shared -fPIC -Wall -o $@ bubble/tests/mock/mock_gpu.c -lpthread -lrt
	ln -sf mock_gpu.so $(B)/ppb2-mock/libcuda.so.1
	ln -sf mock_gpu.so $(B)/ppb2-mock/libnccl.so.2

$(B)/libdp_probe.so: bubble/tests/dp/dp_probe.c | $(B)
	$(CC) -O2 -shared -fPIC -o $@ bubble/tests/dp/dp_probe.c -ldl -lpthread

bubble: $(B)/libppb2.so
bubble-mock: $(B)/libppb2.so $(B)/ppb2-mock/mock_gpu.so

trace: $(B)/libpaod_trace.so
host: $(B)/libpaod_host.so

.PHONY: all trace host bubble bubble-mock

$(B)/t_auto_unit: tools/t_auto_unit.c guest_auto.h pd_plan.h paod.h | $(B)
	$(CC) $(CFLAGS) -I. -pthread -o $@ tools/t_auto_unit.c
