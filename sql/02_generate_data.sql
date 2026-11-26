-- Generates the synthetic portfolio inside the database.
-- Same logic as generate_data.py (segments, behaviors, collections, planted errors).
-- Random draws differ from the Python version, so exact counts differ slightly.
-- Run:  select ews.generate_data();

create or replace function ews.generate_data(p_seed float8 default 0.42)
returns text
language plpgsql
set search_path = ews, ews_hidden, public
as $$
declare
  as_of     constant date := '2026-10-31';
  start_min constant date := '2024-11-01';
  start_max constant date := '2026-04-01';
  i int; k int; j int; r float8;
  v_cid text; v_kid text; v_sector text; v_city text; v_seg text;
  v_income numeric; v_tenor int; v_principal numeric; v_rate numeric; v_inst numeric; v_start date;
  n_due int; trig int; lo int; hi int; step int;
  due date; late int; frac numeric; failed boolean; paid date;
  pid int := 0; tid int := 0;
  days_over int; n_contacts int; contact date;
  stressed boolean; reached boolean; ptp boolean; ptpd date; kept boolean; req text;
begin
  perform setseed(p_seed);
  truncate ews.payments, ews.collections, ews_hidden.ground_truth,
           ews_hidden.injected_quality_issues, ews.contracts, ews.customers;

  for i in 1..5000 loop
    v_cid := 'C' || lpad(i::text, 5, '0');
    v_kid := 'K' || lpad(i::text, 5, '0');

    -- customer (origination data only)
    r := random();
    v_sector := case when r < 0.55 then 'حكومي' when r < 0.93 then 'خاص' else 'عسكري' end;
    v_income := round(((case when v_sector = 'خاص' then 9000 else 12000 end)
                * exp(0.35 * sqrt(-2 * ln(1 - random())) * cos(2 * pi() * random())))::numeric, -2);
    v_income := least(greatest(v_income, 4000), 60000);
    r := random();
    v_city := case when r < 0.32 then 'الرياض' when r < 0.54 then 'جدة' when r < 0.66 then 'الدمام'
                   when r < 0.75 then 'مكة المكرمة' when r < 0.83 then 'المدينة المنورة'
                   when r < 0.89 then 'أبها' when r < 0.95 then 'بريدة' else 'تبوك' end;
    insert into ews.customers values
      (v_cid, 22 + floor(random() * 37)::int, v_city, v_sector, v_income, round((0.10 + random() * 0.23)::numeric, 3));

    -- contract (flat profit rate)
    r := random();
    v_tenor := case when r < 0.15 then 12 when r < 0.35 then 18 when r < 0.70 then 24 else 36 end;
    v_principal := least(greatest(round(v_income * (2 + random() * 3)::numeric, -3), 5000), 150000);
    v_rate := round((0.08 + random() * 0.08)::numeric, 4);
    v_inst := round(v_principal * (1 + v_rate * v_tenor / 12.0) / v_tenor, 2);
    v_start := date_trunc('month', start_min + floor(random() * (start_max - start_min))::int)::date;
    insert into ews.contracts values
      (v_kid, v_cid, case when random() < 0.7 then 'تورق' else 'مرابحة' end,
       v_principal, v_rate, v_tenor, v_inst, v_start);

    -- hidden behavior segment
    r := random();
    v_seg := case when r < 0.80 then 'good' when r < 0.85 then 'chronic_late' when r < 0.92 then 'recovered'
                  when r < 0.98 then 'gradual_default' else 'sudden_default' end;

    n_due := 0;
    for k in 1..v_tenor loop
      exit when (v_start + make_interval(months => k))::date > as_of;
      n_due := k;
    end loop;

    trig := 10000;
    if v_seg in ('gradual_default', 'sudden_default', 'recovered') then
      lo := greatest(1, n_due / 3);
      hi := greatest(lo + 1, n_due - case when v_seg = 'sudden_default' then 2 else 3 end);
      trig := lo + floor(random() * (hi - lo))::int;
    end if;

    -- installments
    for k in 0..n_due - 1 loop
      due := (v_start + make_interval(months => k + 1))::date;
      frac := 1; failed := false;

      if v_seg = 'good' then
        late := (array[0,0,0,0,0,0,1,2,3,5])[1 + floor(random() * 10)::int];
      elsif v_seg = 'chronic_late' then
        late := 5 + floor(random() * 16)::int; failed := random() < 0.15;
      elsif v_seg = 'recovered' then
        if k >= trig and k < trig + 3 then
          late := 8 + floor(random() * 38)::int;
          frac := (array[1.0, 0.5, 0.7])[1 + floor(random() * 3)::int];
          failed := random() < 0.5;
        else
          late := (array[0,0,0,1,2])[1 + floor(random() * 5)::int];
        end if;
      elsif v_seg = 'gradual_default' then
        if k < trig then
          late := (array[0,0,0,1,2])[1 + floor(random() * 5)::int];
        else
          step := k - trig;
          if step < 4 then
            late := 3 + step * 6 + floor(random() * 4)::int;
            frac := case when step < 1 then 1.0 else (array[0.5, 0.6, 0.8, 1.0])[1 + floor(random() * 4)::int] end;
            failed := random() < 0.3 + 0.15 * step;
          else
            late := null; frac := 0; failed := true;
          end if;
        end if;
      else -- sudden_default
        if k < trig then
          late := (array[0,0,0,1])[1 + floor(random() * 4)::int];
        else
          late := null; frac := 0; failed := true;
        end if;
      end if;

      paid := case when late is null then null else due + late end;
      if paid is not null and paid > as_of then paid := null; frac := 0; end if;

      pid := pid + 1;
      insert into ews.payments (payment_id, contract_id, installment_no, due_date, paid_date,
                                amount_due, amount_paid, collection_attempt)
      values ('P' || lpad(pid::text, 7, '0'), v_kid, k + 1, due, paid,
              v_inst, round(v_inst * frac, 2), case when failed then 'فشل' else 'نجح' end);

      -- collection contacts for installments more than 5 days overdue
      days_over := coalesce(late, as_of - due);
      if days_over > 5 then
        n_contacts := case when days_over < 15 then 1 else 2 end;
        for j in 0..n_contacts - 1 loop
          contact := due + 6 + j * 10;
          exit when contact > as_of;
          stressed := v_seg in ('gradual_default', 'sudden_default') and k >= trig;
          reached := random() > case when stressed then 0.55 else 0.15 end;
          ptp := reached and random() < 0.6;
          ptpd := case when ptp then contact + 3 + floor(random() * 7)::int end;
          kept := case when ptp then (paid is not null and paid <= ptpd) end;
          req := 'لا يوجد';
          if reached and v_seg in ('gradual_default', 'recovered') and k >= trig and random() < 0.25 then
            req := case when random() < 0.5 then 'تأجيل' else 'إعادة جدولة' end;
          end if;
          tid := tid + 1;
          insert into ews.collections values
            ('T' || lpad(tid::text, 7, '0'), v_kid, k + 1, contact,
             case when reached then 'تم الرد' else 'لم يرد' end, ptp, ptpd, kept, req);
        end loop;
      end if;
    end loop;

    insert into ews_hidden.ground_truth (customer_id, contract_id, segment, stress_start_installment)
    values (v_cid, v_kid, v_seg, case when trig < 10000 then trig + 1 end);
  end loop;

  -- current DPD and default flag (hidden)
  update ews_hidden.ground_truth g
     set dpd_as_of = coalesce((select as_of - min(p.due_date) from ews.payments p
                               where p.contract_id = g.contract_id and p.paid_date is null), 0);
  update ews_hidden.ground_truth set default_90plus = dpd_as_of >= 90;

  -- plant data-quality issues for the Data Agent
  with x as (select customer_id from ews.customers order by random() limit 25),
       u as (update ews.customers c set city = null from x where c.customer_id = x.customer_id returning c.customer_id)
  insert into ews_hidden.injected_quality_issues select 'customers_missing_city', customer_id from u;

  with x as (select row_id from ews.payments where amount_paid > 0 order by random() limit 8),
       u as (update ews.payments p set amount_paid = -amount_paid from x where p.row_id = x.row_id returning p.payment_id)
  insert into ews_hidden.injected_quality_issues select 'payments_negative_amount', payment_id from u;

  with x as (select row_id from ews.payments where amount_paid > 0 order by random() limit 5),
       u as (update ews.payments p set paid_date = due_date - 400 from x where p.row_id = x.row_id returning p.payment_id)
  insert into ews_hidden.injected_quality_issues select 'payments_paid_date_before_contract', payment_id from u;

  with u as (
    insert into ews.payments (payment_id, contract_id, installment_no, due_date, paid_date,
                              amount_due, amount_paid, collection_attempt)
    select payment_id, contract_id, installment_no, due_date, paid_date, amount_due, amount_paid, collection_attempt
      from ews.payments order by random() limit 15
    returning payment_id)
  insert into ews_hidden.injected_quality_issues select 'payments_duplicated_rows', payment_id from u;

  return format('customers=%s contracts=%s payments=%s collections=%s',
    (select count(*) from ews.customers), (select count(*) from ews.contracts),
    (select count(*) from ews.payments), (select count(*) from ews.collections));
end;
$$;

revoke all on function ews.generate_data(float8) from public, anon, authenticated;
