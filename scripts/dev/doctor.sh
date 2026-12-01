#!/bin/sh
# Read-only checks. Never source .env or print configuration containing secrets.
set -eu
cd "$(dirname "$0")/../.."

fail() {
    printf 'FAIL: %s\n' "$1" >&2
    exit 1
}

command -v docker >/dev/null 2>&1 || fail 'Install Docker Desktop or Docker Engine.'
docker compose version >/dev/null 2>&1 || fail 'Install the Docker Compose plugin or update Docker Desktop.'
docker info >/dev/null 2>&1 || fail 'Start Docker Desktop or the Docker service. Check your Docker context and access permissions.'
printf '%s\n' 'OK: Docker and Compose are ready.'

[ -f .env ] || fail 'Run make setup to create .env, then set POSTGRES_PASSWORD.'
[ -r .env ] || fail 'Check the read permissions of .env.'

# Let Compose read .env and shell overrides. An empty model also allows missing values.
settings=$(printf 'services: {}\n' | docker compose --env-file .env --file - config --environment 2>/dev/null) \
    || fail 'Cannot read .env. Check its syntax and your Docker Compose version.'
password=$(printf '%s\n' "$settings" | sed -n 's/^POSTGRES_PASSWORD=//p')
port=$(printf '%s\n' "$settings" | sed -n 's/^MLFLOW_PORT=//p')
unset settings

case "$password" in
    ''|'replace-with-your-local-password')
        fail 'Set your own POSTGRES_PASSWORD in .env. Check whether a shell variable overrides it.' ;;
esac
unset password
printf '%s\n' 'OK: Password is set (hidden; database login is not tested).'

port=${port:-5000}
case "$port" in
    *[!0-9]*) fail 'MLFLOW_PORT must be a number from 1 to 65535 (or 0 for an automatic port).' ;;
esac
[ "${#port}" -le 5 ] && [ "$port" -le 65535 ] \
    || fail 'MLFLOW_PORT must be between 0 and 65535.'
docker compose config --quiet >/dev/null 2>&1 || fail 'Check compose.yaml and .env for invalid settings.'

if [ "$port" -eq 0 ]; then
    printf '%s\n' 'OK: Docker will choose a free port. Use make status after startup.'
elif [ "$(docker compose port mlflow 5000 2>/dev/null || true)" = "127.0.0.1:$port" ]; then
    printf 'OK: Port %s is used by this project\047s MLflow service.\n' "$port"
else
    command -v nc >/dev/null 2>&1 || fail 'Install netcat (nc) to check the local port.'
    if nc -z -w 1 127.0.0.1 "$port" >/dev/null 2>&1; then
        fail "Port $port is in use. Choose another MLFLOW_PORT in .env (for example 5050) or stop the other service."
    fi
    printf 'OK: No listener detected on 127.0.0.1:%s.\n' "$port"
fi

printf '%s\n' 'Checks passed. You can run make up.'
