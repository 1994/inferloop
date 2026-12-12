mod tojson;

use super::generation_blocks;

#[test]
fn generation_blocks_render_their_body_and_keep_whitespace_control() {
    let template = "{%- if a -%}{%- generation -%}{{ x }}{%- endgeneration -%}{%- endif -%}{% generation %}y{% endgeneration %}";
    assert_eq!(
        generation_blocks(template),
        "{%- if a -%}{%- if true -%}{{ x }}{%- endif -%}{%- endif -%}{% if true %}y{% endif %}"
    );
    // Other statements, and the words inside expressions, are left alone.
    let other = "{% set generation = 1 %}{{ 'generation' }}";
    assert_eq!(generation_blocks(other), other);
}
