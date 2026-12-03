-- Run this once in Supabase -> SQL Editor

create table if not exists public.students (
  id bigint generated always as identity primary key,
  name text not null,
  roll_no text,
  photo_path text not null,
  created_at timestamptz default now()
);

create table if not exists public.attendance (
  id bigint generated always as identity primary key,
  student_id bigint references public.students(id) on delete set null,
  name text not null,
  confidence real,
  marked_at timestamptz default now()
);

-- Create Storage bucket named: student-photos
insert into storage.buckets (id, name, public)
values ('student-photos', 'student-photos', false)
on conflict (id) do nothing;
