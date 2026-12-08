-- =========================================================================
-- Smart Trash Bin — Supabase schema (MVP v1)
-- Run this in the Supabase SQL editor (Project → SQL → New query).
-- =========================================================================

-- gen_random_uuid() is provided by pgcrypto on Supabase. Enable it just in case.
create extension if not exists "pgcrypto";

-- -------------------------------------------------------------------------
-- Table: waste_events
--   One row per detected waste event.
-- -------------------------------------------------------------------------
create table if not exists public.waste_events (
    id           uuid primary key default gen_random_uuid(),
    student_name text           not null,
    class_name   text           not null,
    waste_type   text           not null,
    confidence   double precision not null,
    image_url    text,
    device_id    text           not null,
    created_at   timestamptz    not null default now()
);

-- MVP v2 columns. `add column if not exists` also upgrades an existing v1
-- table without deleting any data.
alter table public.waste_events add column if not exists event_key text;
alter table public.waste_events add column if not exists occurred_at timestamptz;
alter table public.waste_events add column if not exists waste_category text;
alter table public.waste_events add column if not exists actual_side text;
alter table public.waste_events add column if not exists expected_side text;
alter table public.waste_events add column if not exists is_correct boolean;
alter table public.waste_events add column if not exists score_delta integer not null default 0;
alter table public.waste_events add column if not exists classification_source text;

create unique index if not exists waste_events_event_key_idx
    on public.waste_events (event_key) where event_key is not null;

create index if not exists waste_events_class_created_idx
    on public.waste_events (class_name, created_at desc);

create index if not exists waste_events_device_created_idx
    on public.waste_events (device_id, created_at desc);

create index if not exists waste_events_waste_type_idx
    on public.waste_events (waste_type);

-- -------------------------------------------------------------------------
-- Row Level Security
--
-- For MVP we use the service-role key from the Pi, which bypasses RLS.
-- Disable RLS on the table so service-role writes always work, and keep a
-- comment here so the user knows how to enable RLS later.
-- -------------------------------------------------------------------------
alter table public.waste_events disable row level security;

-- When you move past MVP, re-enable RLS and add a policy like:
--   alter table public.waste_events enable row level security;
--   create policy "anon read" on public.waste_events
--     for select to anon using (true);

-- -------------------------------------------------------------------------
-- Storage bucket
--
-- The Pi uploads JPEGs into this bucket. Create it manually in the Supabase
-- dashboard (Storage → New bucket → name "waste_images", private).
-- Then run the policy below so the service-role key can write to it.
-- -------------------------------------------------------------------------
-- insert into storage.buckets (id, name, public)
-- values ('waste_images', 'waste_images', false)
-- on conflict (id) do nothing;
--
-- create policy "service role can upload"
--   on storage.objects for insert
--   to service_role
--   with check (bucket_id = 'waste_images');

-- -------------------------------------------------------------------------
-- Convenience view: most recent events per class.
-- -------------------------------------------------------------------------
drop view if exists public.recent_events;
create view public.recent_events as
select
    event_key,
    coalesce(occurred_at, created_at) as occurred_at,
    class_name,
    student_name,
    waste_type,
    waste_category,
    actual_side,
    expected_side,
    is_correct,
    score_delta,
    confidence,
    image_url,
    device_id,
    created_at
from public.waste_events
order by created_at desc;

-- -------------------------------------------------------------------------
-- Aggregations (optional, useful for a future dashboard)
-- -------------------------------------------------------------------------
drop view if exists public.events_per_class;
create view public.events_per_class as
select
    class_name,
    count(*)                              as event_count,
    count(distinct student_name)          as student_count,
    count(distinct waste_type)            as waste_type_count,
    coalesce(sum(score_delta), 0)         as total_score,
    max(created_at)                       as last_event_at
from public.waste_events
group by class_name;

-- Scoreboard by student. Wrong bin = -1 by default; correct bin = 0.
drop view if exists public.student_scores;
create view public.student_scores as
select
    class_name,
    student_name,
    coalesce(sum(score_delta), 0) as total_score,
    count(*) filter (where is_correct is true) as correct_count,
    count(*) filter (where is_correct is false) as wrong_count,
    max(coalesce(occurred_at, created_at)) as last_event_at
from public.waste_events
group by class_name, student_name;
