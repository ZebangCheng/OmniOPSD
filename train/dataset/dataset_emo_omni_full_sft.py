from dataset.table2_common import register_table2_datasets


register_table2_datasets(output_field="response", include_cot=True, register_ood=True)
