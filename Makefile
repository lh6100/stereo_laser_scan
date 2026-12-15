CXX ?= g++
CXXFLAGS := -std=c++17 -O3 -pthread -Wall -Wextra -fPIC -MMD -MP
OPENCV := $(shell pkg-config --cflags opencv4)
all: stereo-engine libstereo_motor_native.so libstereo_gige_rx.so libpipeline.so motion-test

stereo-engine: engine/server.o
	$(CXX) -o $@ $^ -pthread
libstereo_motor_native.so: motor_native.o
	$(CXX) -shared -o $@ $^ -pthread
libstereo_gige_rx.so: gige_rx_native.o
	$(CXX) -shared -o $@ $^ -pthread
libstereo_reconstruct.so: reconstruct_native.o engine/filters.o engine/surface.o engine/npu.o engine/registration.o
	$(CXX) -shared -o $@ $^ -pthread -ldl
engine/pipeline.o: CXXFLAGS += $(OPENCV)
libpipeline.so: engine/pipeline.o libstereo_gige_rx.so libstereo_reconstruct.so
	$(CXX) -shared -Wl,-z,defs -Wl,-rpath,'$$ORIGIN' -o $@ $^ -pthread -lopencv_imgcodecs -lopencv_core
motion-test: engine/test_motion.o
	$(CXX) -o $@ $^
-include *.d engine/*.d
.PHONY: all
