create table sales (
    city_id integer not null,
    store_id integer not null,
    product_id integer not null,
    third_category_id integer not null,
    dt text not null,
    sale_amount real not null check (sale_amount >= 0),
    stock_hour6_22_cnt integer not null check (stock_hour6_22_cnt between 0 and 16),
    discount real not null,
    activity_flag integer not null,
    holiday_flag integer not null,
    avg_temperature real not null,
    split text not null check (split in ('train', 'eval')),
    primary key (city_id, store_id, product_id, dt)
);

create index sales_category_day on sales (third_category_id, dt);
create index sales_date on sales (dt);
