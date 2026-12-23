-- core.jobs and core.schedules (apps SPEC 5.1). Safe to re-run.
-- Everything is guarded by an existence check, because CREATE ... IF NOT EXISTS
-- still demands the CREATE privilege when the object is already there.

-- Two apps starting together must not both try to create.
SELECT pg_advisory_xact_lock(hashtext('home_jobs.schema'));

DO $$
BEGIN
    IF to_regnamespace('core') IS NULL THEN
        CREATE SCHEMA core;
    END IF;

    IF to_regclass('core.jobs') IS NULL THEN
        CREATE TABLE core.jobs (
            id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            kind         text NOT NULL
                         CONSTRAINT jobs_no_recipe_kind CHECK (lower(kind) NOT LIKE 'recipe.%'),
            needs        text NOT NULL CHECK (needs IN ('cpu', 'ocr', 'embed', 'llm')),
            model_class  text CHECK (model_class IN ('small', 'large', 'vision')),
            payload      jsonb NOT NULL DEFAULT '{}',
            dedupe_key   text UNIQUE,
            priority     integer NOT NULL DEFAULT 100,  -- lower runs first
            run_after    timestamptz NOT NULL DEFAULT now(),
            attempts     integer NOT NULL DEFAULT 0,
            max_attempts integer NOT NULL DEFAULT 3 CHECK (max_attempts > 0),
            status       text NOT NULL DEFAULT 'queued'
                         CHECK (status IN ('queued', 'running', 'done', 'failed', 'dead')),
            locked_by    text,
            heartbeat_at timestamptz,
            result       jsonb,
            error        text,
            CONSTRAINT jobs_model_class_llm CHECK ((needs = 'llm') = (model_class IS NOT NULL))
        );
        CREATE INDEX jobs_claim ON core.jobs (priority, run_after, id) WHERE status = 'queued';
    END IF;

    IF to_regclass('core.schedules') IS NULL THEN
        CREATE TABLE core.schedules (
            name        text PRIMARY KEY,
            cron        text NOT NULL,
            kind        text NOT NULL
                        CONSTRAINT schedules_no_recipe_kind CHECK (lower(kind) NOT LIKE 'recipe.%'),
            needs       text NOT NULL CHECK (needs IN ('cpu', 'ocr', 'embed', 'llm')),
            model_class text CHECK (model_class IN ('small', 'large', 'vision')),
            payload     jsonb NOT NULL DEFAULT '{}',
            enabled     boolean NOT NULL DEFAULT true,
            last_run_at timestamptz,
            CONSTRAINT schedules_model_class_llm
                CHECK ((needs = 'llm') = (model_class IS NOT NULL))
        );
    END IF;
END
$$;
