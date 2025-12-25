#!/bin/bash
# Run all tests with verbose output

set -e

echo "======================================"
echo "Running Metal Miner Alpha Test Suite"
echo "======================================"
echo ""

# Run pytest with coverage
pytest tests/ -v --tb=short

echo ""
echo "======================================"
echo "All tests passed!"
echo "======================================"
