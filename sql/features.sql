with category_daily as (
    select third_category_id, dt,
           sum(case when stock_hour6_22_cnt = 0 then sale_amount else 0 end) as total,
           sum(case when stock_hour6_22_cnt = 0 then 1 else 0 end) as n
    from sales
    group by third_category_id, dt
),
category_history as (
    select third_category_id, dt,
           sum(total) over w / nullif(sum(n) over w, 0) as category_prior
    from category_daily
    window w as (
        partition by third_category_id order by julianday(dt)
        range between 28 preceding and 1 preceding
    )
),
history as (
    select s.*, c.category_prior,
           avg(case when stock_hour6_22_cnt = 0 then sale_amount end) over w as series_prior,
           count(*) over w as history_count,
           avg(sale_amount) over w as raw_mean28,
           avg(stock_hour6_22_cnt) over w as stockout_mean28,
           avg(avg_temperature) over w as temperature_mean28,
           avg(sale_amount) over (
               partition by city_id, store_id, product_id order by julianday(s.dt)
               range between 7 preceding and 7 preceding
           ) as raw_lag7
    from sales s
    join category_history c using (third_category_id, dt)
    window w as (
        partition by city_id, store_id, product_id order by julianday(s.dt)
        range between 28 preceding and 1 preceding
    )
),
recovered as (
    select *, coalesce(series_prior, category_prior, 0) as prior,
           sale_amount + stock_hour6_22_cnt / 16.0 *
              coalesce(series_prior, category_prior, 0) as recovered_demand
    from history
)
select *,
       avg(recovered_demand) over (
           partition by city_id, store_id, product_id order by julianday(dt)
           range between 28 preceding and 1 preceding
       ) as recovered_mean28,
       avg(recovered_demand) over (
           partition by city_id, store_id, product_id order by julianday(dt)
           range between 7 preceding and 7 preceding
       ) as recovered_lag7,
       cast(strftime('%w', dt) as integer) as weekday
from recovered
order by city_id, store_id, product_id, dt;
