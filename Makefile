.PHONY: up down restart build logs up-prod down-prod restart-prod build-prod logs-prod audit audit-frontend

up:
	docker compose up -d --build

down:
	docker compose down

restart:
	docker compose restart

build:
	docker compose build --no-cache

logs:
	docker compose logs -f


up-prod:
	docker compose -f docker-compose.prod.yml up -d --build

down-prod:
	docker compose -f docker-compose.prod.yml down

restart-prod:
	docker compose -f docker-compose.prod.yml restart

build-prod:
	docker compose -f docker-compose.prod.yml build --no-cache

logs-prod:
	docker compose -f docker-compose.prod.yml logs -f


# From backend/ on purpose: the training tests resolve run paths against the working
# directory, and a bare pytest at the root both fails 22 of them and aborts collection
# on the local-only audit folders.
audit:
	cd backend && pytest


audit-frontend:
	npm --prefix frontend test
