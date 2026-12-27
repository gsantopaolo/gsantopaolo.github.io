# The theme puts "licensed under CC BY 4.0" under every post.
# A post with `license: false` keeps all rights, so the line is removed there.

Jekyll::Hooks.register :posts, :post_render do |post|
  next unless post.data["license"] == false

  removed = post.output.sub!(%r{<div class="license-wrapper">.*?</div>}m, "")
  raise "#{post.relative_path}: the theme's license line was not found, so it could not be removed" unless removed
end
