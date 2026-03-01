#!/bin/bash
set -e

echo "Installing python3-devel for build headers..."
dnf install -y python3-devel || yum install -y python3-devel

echo "Installing blosc2 from source..."
su - exx -c "cd /home/exx/PycharmProjects/PythonProject/PythonProject/RITE-NOW && .venv/bin/pip install --no-binary blosc2 blosc2"

echo "Verifying..."
su - exx -c "/home/exx/PycharmProjects/PythonProject/PythonProject/RITE-NOW/.venv/bin/python -c 'import blosc2; print(f\"blosc2 {blosc2.__version__} OK\")'"

echo "Restarting server..."
kill $(lsof -t -i :8080) 2>/dev/null || true
sleep 2
su - exx -c "cd /home/exx/PycharmProjects/PythonProject/PythonProject/RITE-NOW && nohup .venv/bin/python main.py > /tmp/rite_now_server.log 2>&1 &"
sleep 5

if lsof -i :8080 > /dev/null 2>&1; then
    echo "Server is running on port 8080"
else
    echo "Server failed to start. Check /tmp/rite_now_server.log"
fi

echo "Done."
