-- AI Early Warning System: database schema
-- ews        : data the agents can read
-- ews_hidden : ground truth for evaluation only (never given to the agents)

create schema if not exists ews;
create schema if not exists ews_hidden;

create table ews.customers (
  customer_id text primary key,
  age int,
  city text,
  sector text,
  monthly_income_at_origination numeric,
  dbr_at_origination numeric
);

create table ews.contracts (
  contract_id text primary key,
  customer_id text references ews.customers(customer_id),
  product text,
  principal numeric,
  annual_profit_rate numeric,
  tenor_months int,
  installment_amount numeric,
  start_date date
);

-- no primary key on payment_id on purpose: duplicated rows are planted for the Data Agent
create table ews.payments (
  row_id bigint generated always as identity primary key,
  payment_id text,
  contract_id text,
  installment_no int,
  due_date date,
  paid_date date,
  amount_due numeric,
  amount_paid numeric,
  collection_attempt text
);

create table ews.collections (
  contact_id text primary key,
  contract_id text,
  installment_no int,
  contact_date date,
  outcome text,
  promise_to_pay boolean,
  ptp_date date,
  ptp_kept boolean,
  customer_request text
);

create table ews_hidden.ground_truth (
  customer_id text primary key,
  contract_id text,
  segment text,
  stress_start_installment int,
  dpd_as_of int,
  default_90plus boolean
);

create table ews_hidden.injected_quality_issues (
  issue text,
  record_id text
);

create index on ews.payments (contract_id);
create index on ews.collections (contract_id);

-- lock everything down: no access through the public API
alter table ews.customers enable row level security;
alter table ews.contracts enable row level security;
alter table ews.payments enable row level security;
alter table ews.collections enable row level security;
alter table ews_hidden.ground_truth enable row level security;
alter table ews_hidden.injected_quality_issues enable row level security;
