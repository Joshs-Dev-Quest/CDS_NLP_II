.DEFAULT_GOAL := help

.PHONY: help setup

help:
	@printf '%s\n' \
		'Usage: make <target>' \
		'' \
		'  help   Show available commands (default)' \
		'  setup  Create .env from .env.example if it does not exist'

setup:
	@if [ -e .env ] || [ -L .env ]; then \
		printf '%s\n' '.env already exists; left unchanged.'; \
	else \
		(umask 077; cp .env.example .env) && \
		printf '%s\n' '.env created. Set POSTGRES_PASSWORD before starting the database.'; \
	fi
