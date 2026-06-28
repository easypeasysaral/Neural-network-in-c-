CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra

TARGET = train
SOURCES = train.cpp

all: $(TARGET)

$(TARGET): $(SOURCES)
	$(CXX) $(CXXFLAGS) $(SOURCES) -o $(TARGET)

clean:
	rm -f $(TARGET)
