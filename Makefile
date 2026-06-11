CXX      = g++
CXXFLAGS = -std=c++17 -O2 -mavx2 -mfma -fopenmp -Iinclude
SRCS     = src/main.cpp src/utils.cpp src/gemm_naive.cpp \
           src/gemm_tiled.cpp src/gemm_avx2.cpp src/gemm_threaded.cpp
TARGET   = gemm_bench

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRCS)

clean:
	rm -f $(TARGET)
