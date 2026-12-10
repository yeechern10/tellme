# TellMe: product requirements

> TODO (owner): this is a skeleton. Text marked *(from code)* describes what the code does today; everything else is yours to fill in.

## Problem

<!-- Who has the problem, and what is it? -->

## Users

<!-- Who uses TellMe? A single user (personal digest) or many (`users` and `user_keywords` tables exist in the schema)? -->

## Goals

<!-- What a successful TellMe does, ideally measurable. -->

## Non-goals

<!-- What TellMe deliberately does not do. -->

## Current behaviour *(from code)*

- Takes a list of search queries, a time range (past day, week, month or year) and a language.
- Collects news articles, groups them into real-world events, links them to events already stored, and writes a summary and importance score for each new or updated event.
- Tags each event with IPTC media-topic keywords.
- Runs daily through Airflow for a fixed query list and emails the result.

## Requirements

### Functional

<!-- e.g. per-user keyword subscriptions, digest format, delivery channels, UI. -->

### Quality

<!-- e.g. summary accuracy, duplicate-event rate, minimum judger scores. -->

### Operational

<!-- e.g. daily run must finish within N minutes; cost per run; providers allowed. -->

## Open questions

-
